"""Flower clients, local training, and FedAvg update capture

Uses Flower's serverapp strategy API, including Strategy.aggregate_train
See CLAUDE.md, "Settled design decisions", for the API choice

Clients return parameters for FedAvg aggregation
The server captures updates by subtracting the global parameters sent at
the start of the round, keeping shared model values out of the observation

ObservationStore keeps per-client tensors and their layer names for later
attack analysis, with capture reflecting withheld tensors and masked
coordinates when those controls are enabled
Role-specific observations are built later from these stored updates

Real clients and shadow clients share the local-training routine so their
updates use the same training implementation
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .capture import ObservationStore
from .config import RunConfig


@dataclass
class FederationResult:
    """federation outputs used for attack analysis and task evaluation"""

    store: ObservationStore
    # global parameters sent at each captured round
    # shadow replay uses these to match the real clients' starting points
    global_at_round: dict[int, list[np.ndarray]] = field(default_factory=dict)
    final_parameters: list[np.ndarray] = field(default_factory=list)
    layer_names: list[str] = field(default_factory=list)
    rounds_run: int = 0
    # successful participant counts used to check the configured participation
    participants_per_round: dict[int, int] = field(default_factory=dict)


# client data cache

def write_client_cache(cache_dir: str | Path, X: np.ndarray, y: np.ndarray,
                       partitions) -> Path:
    """Write shared feature and label arrays with per-client row indices

    Clients run in separate processes and memory-map these files instead of
    receiving a separate serialized dataset for each task
    Writes X.npy, y.npy, and clients.json, then returns the cache directory
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "X.npy", np.asarray(X, dtype=np.float32))
    np.save(cache_dir / "y.npy", np.asarray(y, dtype=np.int64))
    with open(cache_dir / "clients.json", "w") as f:
        json.dump({str(p.client_id): list(map(int, p.indices)) for p in partitions}, f)
    return cache_dir


_CACHE: dict[str, object] = {}


def load_client_slice(cache_dir: str, partition_id: int):
    """Return the feature and label rows assigned to one client

    Memory-map the shared arrays once per process and cache directory
    Selecting a client's rows materializes that slice as NumPy arrays
    """
    cache_dir = str(cache_dir)
    if _CACHE.get("dir") != cache_dir:
        _CACHE.clear()
        _CACHE["dir"] = cache_dir
        _CACHE["X"] = np.load(Path(cache_dir) / "X.npy", mmap_mode="r")
        _CACHE["y"] = np.load(Path(cache_dir) / "y.npy", mmap_mode="r")
        with open(Path(cache_dir) / "clients.json") as f:
            _CACHE["clients"] = json.load(f)
    idx = np.asarray(_CACHE["clients"][str(partition_id)], dtype=np.int64)
    return np.asarray(_CACHE["X"][idx]), np.asarray(_CACHE["y"][idx])


# local training shared by real and shadow clients

def pick_device(cfg=None, dataset: str | None = None):
    """Use CUDA for CelebA when available, otherwise use CPU

    The explicit dataset argument takes precedence over cfg.data.dataset
    Census stays on CPU to preserve the reference training path
    """
    import torch

    ds = dataset if dataset is not None else (cfg.data.dataset if cfg else None)
    if ds == "celeba" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


_DETERMINISM_APPLIED = False


def enforce_gpu_determinism() -> None:
    """Configure deterministic PyTorch operations once when CUDA is available

    Disable cuDNN benchmarking and request deterministic algorithms
    Unsupported operations produce warnings because warn_only is enabled
    This function returns without changes if CUDA is unavailable

    Call before CUDA work so the cuBLAS workspace setting can take effect
    PyTorch settings are process-wide; the CUDA availability check controls
    whether they are applied, not which devices they subsequently affect
    """
    global _DETERMINISM_APPLIED
    import torch

    if _DETERMINISM_APPLIED or not torch.cuda.is_available():
        return
    # set before CUDA work so cuBLAS can use deterministic workspace settings
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False        # keep kernel selection fixed
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    _DETERMINISM_APPLIED = True


# record-level accounting delta, below 1/N for reference clients of approx. 9,863 rows
DP_DELTA = 1e-5
_LAST_DP: dict | None = None


def dp_for(cfg):
    """Return the configured DP-SGD settings, or None if epsilon is unset or zero

    The requested epsilon is calibrated over cfg.fl.num_rounds local rounds,
    not separately for each local-training call
    local_train combines this round count with its local epoch and batch counts

    The epsilon calculation uses a subsampled accountant while local_train
    disables Poisson sampling, so reported epsilon requires the accounting
    qualification documented beside that setting
    """
    eps = getattr(cfg.mitigation, "dp_epsilon", None)
    if not eps:
        return None
    return {"epsilon": float(eps),
            "delta": DP_DELTA,
            "max_grad_norm": float(getattr(cfg.mitigation, "dp_max_grad_norm", 1.0)),
            "rounds": int(cfg.fl.num_rounds)}


def expected_participants(cfg) -> int:
    """Calculate the client count used for round selection and validation

    Round participation_rate * num_clients, then clamp to at least one and at
    most num_clients, assuming the configured federation has at least one client
    Using the same helper keeps selection and its validation check consistent
    """
    k = max(1, round(cfg.fl.participation_rate * cfg.fl.num_clients))
    return min(k, cfg.fl.num_clients)


def assert_participation_per_round(participants_per_round, cfg) -> None:
    """Require every recorded round to match the configured participant count

    Selection uses a fixed count rather than independent participation draws,
    so the check requires an exact match without a sampling tolerance
    Raises AssertionError for an empty record or any mismatched count
    It does not check whether every expected round is present in the record
    """
    want = expected_participants(cfg)
    if not participants_per_round:
        raise AssertionError(
            "no per-round participation was recorded, so participation cannot "
            f"be verified (design: {want} of {cfg.fl.num_clients} clients per "
            f"round at rate {cfg.fl.participation_rate}). An absent record is "
            "not a passing one.")
    bad = {int(r): int(c) for r, c in sorted(participants_per_round.items())
           if int(c) != want}
    if bad:
        raise AssertionError(
            f"participation deviates from the design: rate "
            f"{cfg.fl.participation_rate} x {cfg.fl.num_clients} clients wants "
            f"exactly {want} per round, but {len(bad)} of "
            f"{len(participants_per_round)} rounds differ -- {bad} "
            "(round: participants). Aggregate statistics scale with how many "
            "updates went into them, so a short round is a different "
            "distribution wearing the same shape.")
    return None


def compose_epsilon(noise_multiplier: float, sample_rate: float, steps: int,
                    delta: float = DP_DELTA) -> float:
    """Calculate epsilon for the given DP-SGD steps using Opacus RDP accounting

    The sample_rate argument uses the accountant's subsampling model
    Applying the result to training requires compatible sampling assumptions
    """
    from opacus.accountants import RDPAccountant

    acct = RDPAccountant()
    for _ in range(int(steps)):
        acct.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
    return float(acct.get_epsilon(delta=delta))


def last_dp_accounting():
    """Return accounting metadata from the most recent DP-enabled training call

    Returns None before any such call in this process
    The record is process-global and is not reset by non-DP training calls
    """
    return _LAST_DP


def withheld_for(cfg) -> int:
    """Return the configured count of top-ranked layers for selective sharing

    Returns zero when another mitigation kind is active or the count is unset
    This helper resolves the count; it does not select or remove layers
    """
    if getattr(cfg.mitigation, "kind", None) != "selective_sharing":
        return 0
    return int(getattr(cfg.mitigation, "num_layers_withheld", 0) or 0)


def compression_for(cfg) -> float:
    """Return the fraction of update coordinates to zero, or 0.0 when unset

    A value of 0.99 retains the largest 1% by magnitude
    This follows the configuration's sparsity convention
    """
    return float(getattr(cfg.mitigation, "compression_ratio", None) or 0.0)


def withheld_names_for(cfg) -> tuple:
    """Return tensor names withheld by the fixed_withholding control

    These names are configured in advance rather than selected by layer ranking
    Returns an empty tuple when the control is inactive or no names are set
    """
    if getattr(cfg.mitigation, "kind", None) != "fixed_withholding":
        return ()
    return tuple(getattr(cfg.mitigation, "withhold_layers", ()) or ())


def mask_support_for(cfg, total: int):
    """Return the random-mask control's boolean mask over flattened coordinates

    True marks a withheld coordinate; None means the control is inactive
    Client and server derive the public mask from the same configuration and
    coordinate count, so they do not need to transmit it separately
    """
    if getattr(cfg.mitigation, "kind", None) != "random_mask":
        return None
    from .mitigations import RandomMask

    return RandomMask(cfg.mitigation).support(int(total))


def apply_withholding(delta, names, withheld: tuple):
    """Zero updates for the named withheld tensors

    Adding these deltas to the incoming global parameters leaves the withheld
    tensors unchanged in the client's contribution to FedAvg
    Tensor names and deltas must use the same order
    """
    if not withheld:
        return delta
    return [np.zeros_like(np.asarray(d)) if n in withheld else d
            for n, d in zip(names, delta)]


def apply_mask(delta, support):
    """Zero masked delta coordinates before constructing the transmitted parameters

    Zero deltas leave those coordinates at their incoming global values
    The mask follows the concatenated tensor order and must cover all coordinates
    Capture uses NaN for these positions to distinguish missing observations
    """
    if support is None:
        return delta
    out, at = [], 0
    for d in delta:
        a = np.asarray(d, dtype=np.float32).copy()
        n = a.size
        a.reshape(-1)[support[at:at + n]] = 0.0
        out.append(a)
        at += n
    return out


def hole_capture(delta, support):
    """Mark masked coordinates as missing with NaN in captured updates

    The transmitted delta uses zero so aggregation can retain the global value
    Capture uses NaN so feature extraction can exclude withheld coordinates
    instead of treating the placeholder as an observed zero
    The mask must follow the same flattened tensor order as delta
    """
    if support is None:
        return delta
    out, at = [], 0
    for d in delta:
        a = np.asarray(d, dtype=np.float32).copy()
        n = a.size
        a.reshape(-1)[support[at:at + n]] = np.nan
        out.append(a)
        at += n
    return out


def sparsify_update(update, s: float):
    """Keep the largest update coordinates by magnitude across all tensors

    s is the fraction zeroed and is expected to lie in [0, 1]
    Retain ceil((1 - s) * coordinate_count) entries with their signs and values
    Selection is global rather than per layer, so a layer may retain no entries

    The client uses this transform for its transmitted update while keeping
    its locally trained parameters dense
    """
    if not s:
        return [np.asarray(a) for a in update]
    flat = np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in update])
    d = flat.size
    keep = int(np.ceil((1.0 - float(s)) * d))
    out_flat = np.zeros_like(flat)
    if keep > 0:
        idx = np.argpartition(np.abs(flat), d - keep)[d - keep:]
        out_flat[idx] = flat[idx]
    out, off = [], 0
    for a in update:
        a = np.asarray(a)
        out.append(out_flat[off:off + a.size].reshape(a.shape).astype(np.float32))
        off += a.size
    return out


def weight_decay_for(cfg) -> float:
    """Return the configured SGD weight-decay coefficient, or 0.0 when unset

    Weight decay changes local training rather than transforming the transmitted
    update, so enabling it does not itself reduce communication
    Shadow training can omit it for an unaware attacker or apply it explicitly
    for a mitigation-aware comparison
    """
    return float(getattr(cfg.mitigation, "l2_lambda", None) or 0.0)


def _owned_dropout_cls():
    """Create a Dropout subclass that draws masks from an explicit generator

    Subclassing preserves isinstance checks used by validators
    The generator is kept outside parameters and buffers so state_dict and
    the layer manifest retain their parameter structure

    During training, scale retained activations by 1/(1-p), as in inverted dropout
    Evaluation and p=0 return the input unchanged
    """
    import torch

    class _OwnedDropout(torch.nn.Dropout):
        def __init__(self, p: float, generator):
            super().__init__(p)
            # keep the generator outside registered state so parameter order stays intact
            object.__setattr__(self, "_own_rng", generator)

        def forward(self, x):
            if not self.training or not self.p:
                return x
            keep = 1.0 - self.p
            mask = torch.rand(x.shape, device=x.device, dtype=x.dtype,
                              generator=self._own_rng) < keep
            return x * mask.to(x.dtype) / keep

    return _OwnedDropout


def _own_dropout(model, generator) -> int:
    """Replace dropout modules with versions using the supplied generator

    Return the replacement count so callers can check whether dropout was found
    The supplied generator should belong to the current local-training call
    """
    import torch

    cls = _owned_dropout_cls()
    n = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Dropout) and not isinstance(child, cls):
                setattr(parent, name, cls(float(child.p), generator))
                n += 1
    return n


def local_train(model, X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int,
                lr: float = 0.01, seed: int = 0, weight_decay: float = 0.0,
                device=None, dp=None):
    """Train one client and return its model on CPU

    Real clients and shadow harvesting use this same routine to keep training
    conditions comparable
    Inputs are feature and class-label arrays; training uses shuffled batches,
    SGD with momentum, and cross-entropy loss

    Use separate seeded generators for CPU batch ordering and device-local
    dropout masks or DP noise
    Each call owns these streams so concurrent shadow clients do not consume
    one process-global random stream in thread-dependent order
    Any additional stochastic training operation should also receive an
    explicit generator; saving and restoring global RNG state does not isolate
    concurrent threads

    Set PyTorch's process-wide intra-operation thread count to one
    CUDA training also applies the deterministic settings above
    For DP-enabled calls, calibrate noise over the configured total rounds and
    store nominal accounting metadata in the process-global _LAST_DP record
    See the sampling qualification beside poisson_sampling=False

    Unwrap Opacus before returning so callers see the original parameter layout
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    # limit intra-operation threads because multiple clients train concurrently
    torch.set_num_threads(1)

    # keep shuffling on a CPU generator so a seed gives the same batch
    # order whether the model trains on CPU or CUDA
    g = torch.Generator().manual_seed(int(seed))
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X)),
                       torch.from_numpy(np.ascontiguousarray(y)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)

    device = torch.device("cpu") if device is None else torch.device(device)
    if device.type == "cuda":
        enforce_gpu_determinism()
    model = model.to(device)

    # give dropout and DP noise a call-local stream to avoid interference
    # between shadow clients running in different threads
    own_rng = torch.Generator(device=device)
    own_rng.manual_seed(int(seed))
    _own_dropout(model, own_rng)

    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                          weight_decay=weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    if dp is not None:
        global _LAST_DP
        from opacus import PrivacyEngine
        from opacus.accountants.utils import get_noise_multiplier

        steps_per_round = epochs * int(np.ceil(len(y) / batch_size))
        total_steps = steps_per_round * int(dp.get("rounds", 1))
        sample_rate = min(1.0, batch_size / max(len(y), 1))
        sigma = get_noise_multiplier(target_epsilon=dp["epsilon"],
                                     target_delta=dp["delta"],
                                     sample_rate=sample_rate, steps=total_steps)
        engine = PrivacyEngine(accountant="rdp")
        model, opt, loader = engine.make_private(
            module=model, optimizer=opt, data_loader=loader,
            noise_multiplier=sigma, max_grad_norm=dp["max_grad_norm"],
            # use this call's generator so DP noise does not depend on other threads
            noise_generator=own_rng,
            # preserve the seeded shuffled batches rather than switching to Poisson sampling
            # the accountant assumes Poisson subsampling, so its amplification
            # assumptions do not match this loader
            # nominal epsilon can understate privacy loss; it is not a validated
            # guarantee for this sampling scheme
            # see tests/test_epsilon_accounting.py for the accounting comparison
            poisson_sampling=False)
        _LAST_DP = {"noise_multiplier": float(sigma), "sample_rate": float(sample_rate),
                    "steps_per_round": int(steps_per_round), "steps": int(total_steps),
                    "delta": dp["delta"], "target_epsilon": dp["epsilon"],
                    "epsilon_total": compose_epsilon(sigma, sample_rate, total_steps,
                                                     dp["delta"]),
                    "epsilon_per_round": compose_epsilon(sigma, sample_rate,
                                                         steps_per_round, dp["delta"])}
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    # unwrap Opacus so parameter access still matches the layer manifest
    model = getattr(model, "_module", model)
    # return to CPU for NumPy-based capture and feature extraction
    return model.to("cpu")


def get_parameters(model) -> list[np.ndarray]:
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def set_parameters(model, arrays) -> None:
    import torch

    with torch.no_grad():
        for p, a in zip(model.parameters(), arrays):
            p.copy_(torch.from_numpy(np.asarray(a, dtype=np.float32)))


def layer_names(model) -> list[str]:
    return [n for n, _ in model.named_parameters()]


# federation execution

def run_federation(cfg: RunConfig, data, partitions, store: ObservationStore,
                   seed: int, cache_dir: str | Path,
                   timings=None) -> FederationResult:
    """Run a FedAvg federation and capture client updates at configured store rounds

    Write the shared client cache, select participants by stable partition ID,
    and record their updates relative to each round's incoming global model
    Capture removes fixed-withheld tensors and marks random-masked coordinates
    as NaN to match the adversary's available observations

    Return captured observations, replay starting parameters, final global
    parameters, and per-round successful participant counts
    The provided store controls which rounds are captured
    """
    from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import Grid, ServerApp
    from flwr.serverapp.strategy import FedAvg
    from flwr.simulation import run_simulation

    from .experiment import set_all_seeds
    from .models import build_model

    set_all_seeds(seed)

    cache_dir = str(write_client_cache(cache_dir, data.X, data.y, partitions))
    template = build_model(cfg.data, in_features=data.meta.in_features,
                           dropout_p=cfg.mitigation.dropout_p)
    names = layer_names(template)
    result = FederationResult(store=store, layer_names=names)

    scored = set(cfg.fl.attack_eval_rounds)
    in_features = data.meta.in_features
    dropout_p = cfg.mitigation.dropout_p
    dataset_key = cfg.data.dataset
    local_epochs, batch_size = cfg.fl.local_epochs, cfg.fl.batch_size

    class CapturingFedAvg(FedAvg):
        """capture client deltas and their starting global parameters during FedAvg"""

        def __init__(self, **kw):
            super().__init__(**kw)
            self._global: list[np.ndarray] = []

        def configure_train(self, server_round, arrays, config, grid):
            # select by stable partition ID because Ray node IDs can change
            # between runs, even with the same sampler seed
            config["participants"] = ",".join(
                str(p) for p in _participants(server_round))
            # retain the sent parameters as the reference for client deltas
            self._global = [a.numpy() for a in arrays.values()]
            # save globals for every captured round because a checkpoint may use
            # an earlier client update that shadow replay must reproduce
            if store.should_capture(server_round):
                result.global_at_round[server_round] = [g.copy() for g in self._global]
                # persist starting parameters so later analysis can replay shadows
                # without rerunning the federation
                store.record_globals(server_round, self._global)
            return super().configure_train(server_round, arrays, config, grid)

        def aggregate_train(self, server_round, replies):
            # remove skipped clients before capture and aggregation so absence
            # is not represented as a received zero update
            replies = [m for m in replies
                       if m.has_error() or _participated(m)]
            # fix the summation order because floating-point addition depends
            # on order and Ray replies can arrive in a different sequence
            replies = sorted(list(replies), key=_partition_id)
            if store.should_capture(server_round):
                per_client: dict[str, list[np.ndarray]] = {}
                for msg in replies:
                    if msg.has_error():
                        continue
                    arrays = [a.numpy() for rec in msg.content.array_records.values()
                              for a in rec.values()]
                    pid = _partition_id(msg)
                    # subtract the shared starting model to isolate the client update
                    per_client[str(pid)] = [
                        np.asarray(new, dtype=np.float32) - np.asarray(old, dtype=np.float32)
                        for new, old in zip(arrays, self._global)
                    ]
                # remove withheld tensors and mark masked coordinates as missing
                # so capture reflects the information available to the attacker
                cap_names = list(names)
                if withheld_names_for(cfg):
                    drop = withheld_names_for(cfg)
                    keep = [i for i, n in enumerate(names) if n not in drop]
                    cap_names = [names[i] for i in keep]
                    per_client = {c: [u[i] for i in keep]
                                  for c, u in per_client.items()}
                cap_support = mask_support_for(
                    cfg, sum(np.asarray(a).size for a in self._global))
                if cap_support is not None:
                    per_client = {c: hole_capture(u, cap_support)
                                  for c, u in per_client.items()}
                store.record_round(server_round, per_client, layer_names=cap_names)
            result.rounds_run = max(result.rounds_run, server_round)
            result.participants_per_round[server_round] = len(
                [m for m in replies if not m.has_error()])
            return super().aggregate_train(server_round, replies)

    def _participants(server_round: int) -> list[int]:
        """Select stable partition IDs using the run seed and round number

        Repeated runs with the same configuration and seed select the same cohort
        for a given round, independently of Ray's assigned node IDs
        """
        # share the count calculation with the participation check
        k = expected_participants(cfg)
        if k >= cfg.fl.num_clients:
            return list(range(cfg.fl.num_clients))
        rng = np.random.default_rng(seed * 1_000_003 + server_round)
        return sorted(rng.choice(cfg.fl.num_clients, size=k, replace=False).tolist())

    def _participated(msg) -> bool:
        for rec in msg.content.metric_records.values():
            if "participated" in rec:
                return bool(int(rec["participated"]))
        return True

    def _partition_id(msg) -> int:
        for rec in msg.content.metric_records.values():
            if "partition-id" in rec:
                return int(rec["partition-id"])
        return int(msg.metadata.src_node_id)

    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        from .models import build_model as _build

        pid = int(context.node_config["partition-id"])
        rnd = int(msg.content.config_records["config"]["server-round"])

        # unselected clients return without training and are excluded before
        # capture and aggregation using the participated metric
        chosen = msg.content.config_records["config"].get("participants")
        if chosen is not None and pid not in {int(x) for x in str(chosen).split(",")}:
            return Message(
                RecordDict({
                    "arrays": ArrayRecord([a.numpy() for rec
                                           in msg.content.array_records.values()
                                           for a in rec.values()]),
                    "metrics": MetricRecord({"num-examples": 0, "partition-id": pid,
                                             "participated": 0}),
                }),
                reply_to=msg,
            )
        X, y = load_client_slice(cache_dir, pid)

        model = _build_for(dataset_key, in_features, dropout_p, _build)
        incoming = [a.numpy() for rec in msg.content.array_records.values()
                    for a in rec.values()]
        set_parameters(model, incoming)
        # vary the training seed by run, round, and stable client identity
        local_train(model, X, y, epochs=local_epochs, batch_size=batch_size,
                    seed=seed * 1_000_003 + rnd * 1_009 + pid,
                    device=pick_device(cfg), weight_decay=weight_decay_for(cfg),
                    dp=dp_for(cfg))

        # transmit global + sparsified delta while leaving the local model dense
        trained = get_parameters(model)
        s_ratio = compression_for(cfg)
        if s_ratio:
            delta = [np.asarray(t) - np.asarray(g) for t, g in zip(trained, incoming)]
            trained = [np.asarray(g) + d for g, d in
                       zip(incoming, sparsify_update(delta, s_ratio))]

        # zero withheld contributions in the transmitted delta so those
        # coordinates retain their incoming global values
        # keep this step after compression to preserve the transform order
        withheld = withheld_names_for(cfg)
        support = mask_support_for(cfg, sum(np.asarray(a).size for a in trained))
        if withheld or support is not None:
            delta = [np.asarray(t) - np.asarray(g) for t, g in zip(trained, incoming)]
            delta = apply_withholding(delta, names, withheld)
            delta = apply_mask(delta, support)
            trained = [np.asarray(g) + d for g, d in zip(incoming, delta)]

        return Message(
            RecordDict({
                "arrays": ArrayRecord(trained),
                "metrics": MetricRecord({"num-examples": len(y), "partition-id": pid,
                                         "participated": 1}),
            }),
            reply_to=msg,
        )

    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        # dispatch to every node and enforce the chosen cohort inside train
        # this keeps participation tied to stable partition ids
        strategy = CapturingFedAvg(
            fraction_train=1.0,
            fraction_evaluate=0.0,
            min_train_nodes=cfg.fl.num_clients,
            min_available_nodes=cfg.fl.num_clients,
        )
        out = strategy.start(
            grid,
            ArrayRecord(get_parameters(template)),
            num_rounds=cfg.fl.num_rounds,
            train_config=ConfigRecord({"server-round": 0}),
        )
        if out.arrays is not None:
            result.final_parameters = [a.numpy() for a in out.arrays.values()]

    ctx = timings.time("federation") if timings is not None else _null()
    with ctx:
        # cap this federation's Ray cluster when several federations share
        # the machine, avoiding competition for all available CPU cores
        backend: dict = {"client_resources": {"num_cpus": 1, "num_gpus": 0.0}}
        _ray_cpus = os.environ.get("PIAFL_RAY_CPUS")
        if _ray_cpus:
            backend["init_args"] = {"num_cpus": int(_ray_cpus),
                                    "include_dashboard": False}
        run_simulation(
            server_app=server_app,
            client_app=client_app,
            num_supernodes=cfg.fl.num_clients,
            backend_config=backend,
        )
    return result


def _build_for(dataset_key, in_features, dropout_p, builder):
    from .config import DataConfig

    return builder(DataConfig(dataset=dataset_key), in_features=in_features,
                   dropout_p=dropout_p)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

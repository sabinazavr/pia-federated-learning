"""Property inference from FL updates.

Shadow clients provide labelled updates for training an attack classifier.
Captured target updates are then converted to the same feature format and
scored.
Role-specific observation builders control which updates the
adversary can see without changing the stored federation run.

`run_attack` supports per-client server observations. Aggregate roles use
`observe_target` or `enumerate_target_observations`, with labels tied to a
designated target client's property.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import AttackConfig, RunConfig

# Default secondary classifier for checking sensitivity to attack-model choice.
ROBUSTNESS_MODEL = "mlp"


# Per-client observations

def observe(store, role: str, coalition_size: int = 1, target_cid: int | None = None,
            rounds: list[int] | None = None) -> dict[str, dict[int, np.ndarray]]:
    """Load individual client updates for the server_per_client role.

    Returns {client_key: {round: flat_update}}, omitting rounds in which a
    client has no stored update. If rounds is omitted, use all captured rounds.

    Every observed client can be scored against its own property label.
    coalition_size and target_cid are unused here
    aggregate roles require
    one of the designated-target observation builders and raise
    NotImplementedError in this function.
    """
    rounds = rounds if rounds is not None else store.captured_rounds()

    if role == "server_per_client":
        per_round = {r: store.load_round(r) for r in rounds}
        clients = sorted({c for r in per_round.values() for c in r})
        return {c: {r: per_round[r][c] for r in rounds if c in per_round[r]}
                for c in clients}

    raise NotImplementedError(
        f"role {role!r} observes an AGGREGATE, so it needs client labels and a "
        "designated target. Build those observations with "
        "attack.enumerate_target_observations (exhaustive, preferred where the "
        "space is enumerable — see attack.is_enumerable) or "
        "attack.observe_target (sampled). Both take shadow_obs_sizes and refuse "
        "a shadow/target cardinality mismatch themselves. "
        f"run_attack serves {'server_per_client'!r} only."
    )


# Aggregate observations

# Roles that observe an aggregate rather than an individual update.
# Labels refer to a designated target client within the observed group.
AGGREGATE_ROLES = ("server_aggregate", "client", "colluding_clients", "server_client")


def aggregate_of(per_round: dict[int, dict[str, np.ndarray]], members: list[str],
                 rounds: list[int]) -> dict[int, np.ndarray]:
    """Average the available member updates separately for each requested round.

    Clients have equal dataset sizes by construction, so uniform weights match
    their FedAvg weights. Missing members are skipped; a round with no available
    member updates is omitted from the result.
    """
    out: dict[int, np.ndarray] = {}
    for r in rounds:
        ups = [per_round[r][m] for m in members if m in per_round.get(r, {})]
        if ups:
            out[r] = np.mean(np.stack(ups), axis=0)
    return out


def observe_target(per_round: dict[int, dict[str, np.ndarray]],
                   labels: dict[str, int], role: str, rounds: list[int],
                   coalition_size: int = 1, n_samples: int = 60, seed: int = 0,
                   shadow_obs_sizes=None):
    """Sample aggregate observations labelled by a designated client's property.

    The target remains in the observed group. server_aggregate includes all
    clients; client and server_client remove one non-target client.
    colluding_clients removes a sampled coalition of non-target clients.
    For a mean over m available updates, the target's contribution has weight
    1/m when it participates.
    Removing all other clients isolates its update.

    For server_aggregate, changing the designated target leaves the observation
    unchanged.
    Use reports_auc to exclude this role from AUC reporting.

    Target selection alternates between labels 1 and 0.
    Labels are balanced
    when both classes are present and `n_samples` is even; draws for an absent
    class are skipped. Returns (observations, labels, target_groups, sizes),
    where sizes count group members rather than updates available in each round.

    If `shadow_obs_sizes` is supplied, check aggregate sizes against the shadow
    side before returning. This check does not consume random draws.
    """
    rng = np.random.default_rng(seed)
    cids = sorted(labels, key=lambda c: int(c))
    n = len(cids)
    highs = [c for c in cids if labels[c] == 1]
    lows = [c for c in cids if labels[c] == 0]

    obs: list[dict[int, np.ndarray]] = []
    ys: list[int] = []
    groups: list[str] = []
    sizes: list[int] = []

    for i in range(n_samples):
        # Alternate target classes to balance draws when both classes are available.
        pool = highs if i % 2 == 0 else lows
        if not pool:
            continue
        target = str(rng.choice(pool))

        if role == "server_aggregate":
            members = list(cids)                      # The server observes the full group.
        elif role == "server_client":
            # Keep the target in the residual by choosing another client to reveal its update.
            revealer = str(rng.choice([c for c in cids if c != target]))
            members = [c for c in cids if c != revealer]
        elif role == "colluding_clients":
            k = max(1, min(coalition_size, n - 1))
            others = [c for c in cids if c != target]
            coalition = set(rng.choice(others, size=min(k, len(others)), replace=False))
            members = [c for c in cids if c not in coalition]
        elif role == "client":
            # The curious client removes its own update; the target remains observed.
            curious = str(rng.choice([c for c in cids if c != target]))
            members = [c for c in cids if c != curious]
        else:
            raise ValueError(f"unknown aggregate role {role!r}")

        if target not in members:
            continue                                  # Ignore groups that do not contain the target.
        obs.append(aggregate_of(per_round, members, rounds))
        ys.append(int(labels[target]))
        groups.append(f"t{target}")
        sizes.append(len(members))

    if shadow_obs_sizes is not None:
        assert_matched_cardinality(shadow_obs_sizes, sizes, role)
    return obs, np.asarray(ys), groups, sizes


def shadow_federations(shadow_labels: dict[str, int], federation_size: int,
                       seed: int = 0) -> list[dict[str, int]]:
    """Group shadow clients into balanced cohorts for aggregate observations.

    Use the target federation size so shadow and target averages combine
    comparable numbers of updates. Averages over much larger shadow cohorts
    would have different variability.

    Each cohort contains `federation_size // 2` clients of each label. Matching
    the requested size therefore assumes an even federation size. Clients left
    over after forming complete balanced cohorts are unused.
    """
    rng = np.random.default_rng(seed)
    highs = [c for c, v in shadow_labels.items() if v == 1]
    lows = [c for c, v in shadow_labels.items() if v == 0]
    rng.shuffle(highs)
    rng.shuffle(lows)

    half = federation_size // 2
    n_fed = min(len(highs) // half, len(lows) // half) if half else 0
    feds = []
    for i in range(n_fed):
        members = highs[i * half:(i + 1) * half] + lows[i * half:(i + 1) * half]
        feds.append({m: shadow_labels[m] for m in members})
    return feds


def is_enumerable(role: str, n_clients: int, coalition_size: int = 1) -> bool:
    """Return whether this implementation supports exhaustive observations.

    Enumerating a small space avoids repeated random draws being treated as
    independent observations, which can make confidence intervals too narrow.
    Colluding roles are enumerated only when the residual is a single client.
    """
    if role in ("server_aggregate", "client", "server_client", "server_per_client"):
        return True
    if role == "colluding_clients":
        return coalition_size >= n_clients - 1
    return False


def reports_auc(role: str) -> bool:
    """Return whether the role has observations suitable for AUC reporting.

    The full server aggregate is unchanged when a different target is
    designated. It therefore provides no target-specific observations to rank.
    """
    return role != "server_aggregate"


def distinct_observations(obs, ys, rounds):
    """Remove duplicate (observation, label) pairs, preserving their first order.

    The same aggregate may have different labels for different designated
    targets. Keep those pairs distinct so neither label is discarded.
    """
    seen, o_out, y_out = set(), [], []
    for o, y in zip(obs, ys):
        key = (tuple(np.concatenate([np.asarray(o[r]).ravel() for r in rounds]).tolist()),
               int(y))
        if key in seen:
            continue
        seen.add(key)
        o_out.append(o)
        y_out.append(int(y))
    return o_out, y_out


def enumerate_target_observations(per_round, labels, role: str, rounds,
                                  coalition_size: int = 1,
                                  shadow_obs_sizes=None):
    """Enumerate the supported role's observations without repeated sampling.

    For `colluding_clients` with k = N-1, return one isolated update per target.
    For `client` and `server_client`, return every (target, removed_client) pair
    with different clients. Different pairs may share an aggregate.
    For `server_aggregate`, return one observation with label None because the
    aggregate does not depend on the target.

    Returns (observations, labels, groups, sizes). Client IDs are taken from the
    first requested round, so that round must exist and define the intended
    client set. Sizes count selected members, not per-round participation.

    When `shadow_obs_sizes` is supplied, validate aggregate sizes before
    returning. Smaller colluding coalitions must use `observe_target`.
    """
    cids = sorted(per_round[rounds[0]], key=lambda c: int(c))
    obs, ys, groups, sizes = [], [], [], []

    if role == "server_aggregate":
        obs.append(aggregate_of(per_round, list(cids), rounds))
        ys.append(None)                      # The aggregate is shared by targets of either class
        groups.append("all")
        sizes.append(len(cids))
        if shadow_obs_sizes is not None:
            assert_matched_cardinality(shadow_obs_sizes, sizes, role)
        return obs, ys, groups, sizes

    for target in cids:
        if role == "colluding_clients":
            if coalition_size < len(cids) - 1:
                raise ValueError("only k = N-1 is enumerable; smaller k must be sampled")
            members = [target]
        elif role in ("client", "server_client"):
            for removed in cids:
                if removed == target:
                    continue
                members = [c for c in cids if c != removed]
                obs.append(aggregate_of(per_round, members, rounds))
                ys.append(int(labels[target]))
                groups.append(f"t{target}_r{removed}")
                sizes.append(len(members))
            continue
        else:
            raise ValueError(f"role {role!r} is not enumerable")
        obs.append(aggregate_of(per_round, members, rounds))
        ys.append(int(labels[target]))
        groups.append(f"t{target}")
        sizes.append(len(members))
    if shadow_obs_sizes is not None:
        assert_matched_cardinality(shadow_obs_sizes, sizes, role)
    return obs, ys, groups, sizes


def scoring_checkpoints(cfg, store) -> list[int]:
    """Return configured attack checkpoints up to the latest captured round.

    Capturing every training round should not add feature blocks beyond the
    configured evaluation checkpoints. Extra blocks can introduce different
    missing-round patterns for shadow and target clients.

    Return an empty list when no rounds were captured. Checkpoints need not
    have an exact stored update; this function only applies the upper bound.
    """
    captured = list(store.captured_rounds())
    if not captured:
        return []
    hi = max(captured)
    return [int(r) for r in cfg.fl.attack_eval_rounds if int(r) <= hi]


def assert_feature_width_for_checkpoints(width: int, n_checkpoints: int,
                                         per_round: int) -> int:
    """Validate feature width against the configured checkpoint count.

    Shadow and target widths can agree even if both include unintended rounds.
    Check against `n_checkpoints * per_round` and raise ValueError on a mismatch.
    Return the validated width as an integer.
    """
    expected = int(n_checkpoints) * int(per_round)
    if int(width) != expected:
        implied = (int(width) / per_round) if per_round else float("nan")
        raise ValueError(
            f"feature width {width} != {expected} "
            f"({n_checkpoints} checkpoints x {per_round} per round). "
            f"That width implies {implied:.0f} rounds, so the featuriser is "
            "reading rounds the design did not score -- the zero-fill defect.")
    return int(width)


#: Allow a difference of up to 10 percentage points in overall zero fractions.
#: This leaves room for incidental zeros while detecting larger mismatches.
SUPPORT_TOLERANCE = 0.10


def assert_matched_support(shadow_X, target_X, role: str,
                           tol: float = SUPPORT_TOLERANCE) -> None:
    """Check whether shadow and target features have similar fractions of zeros.

    Matching widths and aggregate sizes does not rule out a mismatch caused by
    missing-round zero padding. Raise ValueError if the absolute difference in
    zero fractions exceeds `tol`; skip the check if either array is empty.

    This compares overall zero fractions, not the positions of individual zeros.
    """
    import numpy as np

    s = np.asarray(shadow_X, dtype=float)
    t = np.asarray(target_X, dtype=float)
    if s.size == 0 or t.size == 0:
        return None
    s_zero = float((s == 0).mean())
    t_zero = float((t == 0).mean())
    if abs(s_zero - t_zero) > tol:
        raise ValueError(
            f"role {role!r}: shadow and target features share a width of "
            f"{s.shape[-1]} but not their SUPPORT -- shadow is "
            f"{s_zero:.1%} zeros, target {t_zero:.1%}. Equal width with unequal "
            "density is the dense-shadow/sparse-target trap: the attack is "
            "fitted on one distribution and applied to another, and every "
            "existing guard passes it because the widths agree. Score at the "
            "configured checkpoints (attack.scoring_checkpoints) so both sides "
            "carry the same missingness.")
    return None


def target_missingness(per_round) -> dict[str, list[int]]:
    """Return {client_id: sorted_rounds_with_updates} from captured observations.

    These patterns can be used to give shadows the targets' participation gaps.
    Clients with no captured updates do not appear in the result.
    """
    presence: dict[str, list[int]] = {}
    for r in sorted(per_round):
        for cid in per_round[r]:
            presence.setdefault(str(cid), []).append(int(r))
    return presence


def rate_drawn_patterns(n_shadows: int, captured, rate: float,
                        seed: int) -> dict[str, list[int]]:
    """Draw one round-presence pattern per shadow at the participation rate.

    This matches missingness in distribution rather than copying the targets'
    observed patterns. The seed formula and draw order reproduce the policy in
    `harnesses/rerun_v2.py`: draw once per captured round for each shadow.

    Zero-padded keys preserve shadow order when the masking function sorts keys
    as strings; otherwise key "10" would precede key "2".
    """
    rng = np.random.default_rng(int(seed) * 7919 + 13)
    rounds = [int(r) for r in captured]
    return {f"{i:06d}": [r for r in rounds if rng.random() < float(rate)]
            for i in range(int(n_shadows))}


def mask_shadows_to_target_missingness(shadow_obs, target_presence, checkpoints):
    """Apply supplied round-presence patterns to shadow updates at checkpoints.

    Assign patterns in sorted key order, cycling when there are more shadows
    than patterns. The patterns may be observed target participation or draws
    from `rate_drawn_patterns`; this function adds no randomness.

    Use `capture.latest_at_checkpoints`, as on the target side, to select each
    shadow's latest available update at or before a checkpoint. Drop a shadow
    if no update is available at any checkpoint. This avoids retaining a wholly
    unobserved shadow as an all-zero training example.

    Returns (masked, kept), where `kept` contains indices into `shadow_obs`.
    Use those indices to keep labels, prevalences, and groups aligned.
    Raises ValueError if no participation patterns are supplied.
    """
    from .capture import latest_at_checkpoints

    ckpts = sorted(int(c) for c in checkpoints)
    patterns = [target_presence[k] for k in sorted(target_presence, key=str)]
    if not patterns:
        raise ValueError(
            "no target presence patterns: shadows cannot be masked to a "
            "missingness that was never read. Pass target_missingness(per_round).")

    masked, kept = [], []
    for i, obs in enumerate(shadow_obs):
        rounds = [int(r) for r in patterns[i % len(patterns)] if int(r) in obs]
        one, _ = latest_at_checkpoints({r: {"s": obs[r]} for r in rounds}, ckpts)
        got = one.get("s")
        if not got:
            continue
        masked.append(got)
        kept.append(i)
    return masked, kept


def assert_matched_cardinality(shadow_obs_sizes, target_obs_sizes, role: str) -> None:
    """Check that shadow and target aggregates use the same set of group sizes.

    Averaging different numbers of updates can change aggregate statistics and
    create a mismatch between attack training and evaluation. Raise ValueError
    when the sets differ. Frequencies of each size and per-round participation
    are not compared here.
    """
    s, t = set(shadow_obs_sizes), set(target_obs_sizes)
    if s != t:
        raise ValueError(
            f"role {role!r}: shadow aggregates average over {sorted(s)} clients "
            f"but target aggregates over {sorted(t)}. Aggregate statistics scale "
            "with cardinality, so these are different distributions — group the "
            "shadow clients into federations of the target's size "
            "(attack.shadow_federations)."
        )


# Feature extraction

#: Summary statistics computed for each parameter tensor.
_STATS = ("mean", "std", "l2", "min", "max", "frac_pos")


def _layer_stats(v: np.ndarray) -> list[float]:
    if v.size == 0:
        return [0.0] * len(_STATS)
    # NaN marks withheld coordinates. Exclude them so the mask does not
    # introduce artificial zeros into the summary statistics.
    if np.isnan(v).any():
        v = v[~np.isnan(v)]
        if v.size == 0:
            return [0.0] * len(_STATS)
    return [
        float(v.mean()), float(v.std()), float(np.linalg.norm(v)),
        float(v.min()), float(v.max()), float((v > 0).mean()),
    ]


def _per_input_block(w: np.ndarray) -> np.ndarray:
    """Summarise the first weight tensor using only observed coordinates.

    For a Linear weight of shape (out_features, in_features), return one column
    norm per input feature. For other tensor shapes, flatten absolute values.

    NaN marks withheld coordinates. Exclude them, dropping Linear columns with
    no observed entries. A fixed output width assumes the same public mask for
    all clients, rounds, and shadows.
    """
    if not np.isnan(w).any():
        return np.linalg.norm(w, axis=0) if w.ndim == 2 else np.abs(w).ravel()
    if w.ndim == 2:
        present = ~np.isnan(w)
        counts = present.sum(axis=0)
        cols = np.flatnonzero(counts > 0)
        sq = np.where(present, np.nan_to_num(w, nan=0.0) ** 2, 0.0)
        return np.sqrt(sq[:, cols].sum(axis=0))
    flat = w.ravel()
    return np.abs(flat[~np.isnan(flat)])


def make_features(observation: dict[int, np.ndarray], layer_spec,
                  rounds: list[int], exclude_inputs: set[int] | None = None) -> np.ndarray:
    """Convert one observation to a feature vector in the requested round order.

    Each round contributes six statistics per parameter tensor: mean, standard
    deviation, L2 norm, minimum, maximum, and fraction of positive coordinates.
    If the first tensor is a weight matrix, also include one column norm per
    input feature. For a higher-dimensional first tensor, include flattened
    absolute coordinates instead. Missing rounds contribute zero-filled blocks.

    `exclude_inputs` removes input columns from a two-dimensional first weight
    matrix, both from its summary statistics and its per-input norms. Excluding
    every one-hot column for the property removes this direct feature path;
    other features and layers may still reveal the property.

    Use the same layer specification, exclusions, and coordinate mask for
    shadow and target observations to keep their feature vectors compatible.
    """
    names = list(layer_spec.names)
    first_weight = names[0]
    width = _feature_width(layer_spec, exclude_inputs)

    blocks: list[np.ndarray] = []
    for r in rounds:
        flat = observation.get(r)
        if flat is None:
            # Reserve this round's block to keep feature positions aligned.
            blocks.append(np.zeros(width, dtype=np.float32))
            continue
        layers = layer_spec.unflatten(np.asarray(flat, dtype=np.float32))

        has_block = len(layer_spec.shapes[0]) >= 2
        w = layers[first_weight]
        if exclude_inputs and w.ndim == 2:
            keep = np.setdiff1d(np.arange(w.shape[1]), np.fromiter(exclude_inputs, int))
            w = w[:, keep]

        stats: list[float] = []
        for name in names:
            v = w.ravel() if name == first_weight else layers[name].ravel()
            stats.extend(_layer_stats(v))

        # Linear weights yield one norm per input column; higher-dimensional
        # weights contribute flattened magnitudes.
        per_input = _per_input_block(w)
        stat_vec = np.asarray(stats, dtype=np.float32)
        blocks.append(np.concatenate([stat_vec, per_input.astype(np.float32)])
                      if has_block else stat_vec)
    return np.concatenate(blocks)


def make_features_cnn(observation: dict[int, np.ndarray], layer_spec,
                      rounds: list[int]) -> np.ndarray:
    """Summarise update magnitudes with pooling suited to convolutional tensors.

    For convolutional weights shaped (out_channels, in_channels, height, width),
    take the maximum absolute value over the spatial kernel axes and flatten.
    For two-dimensional weights, take a maximum over inputs for each output
    unit. Flatten other tensors, including biases, without pooling.

    Concatenate blocks in the requested round order. Missing rounds contribute
    zero-filled blocks. `make_features_melis` adds L2 normalisation to this
    magnitude-and-pooling representation.
    """
    blocks: list[np.ndarray] = []
    for r in rounds:
        flat = observation.get(r)
        if flat is None:
            blocks.append(np.zeros(_cnn_width(layer_spec), dtype=np.float32))
            continue
        layers = layer_spec.unflatten(np.asarray(flat, dtype=np.float32))
        parts: list[np.ndarray] = []
        for name in layer_spec.names:
            v = np.abs(layers[name])
            if v.ndim == 4:               # Convolution: (out_channels, in_channels, height, width).
                parts.append(v.max(axis=(2, 3)).ravel())
            elif v.ndim == 2:             # One maximum magnitude per output unit.
                parts.append(v.max(axis=1).ravel())
            else:                         # Keep all coordinates for biases and other tensor shapes.
                parts.append(v.ravel())
        blocks.append(np.concatenate(parts).astype(np.float32))
    return np.concatenate(blocks)


def _cnn_width(layer_spec) -> int:
    w = 0
    for shp in layer_spec.shapes:
        if len(shp) == 4:
            w += shp[0] * shp[1]
        elif len(shp) == 2:
            w += shp[0]
        else:
            w += int(np.prod(shp)) if shp else 1
    return w


def make_features_last_layer(observation: dict[int, np.ndarray], layer_spec,
                             rounds: list[int]) -> np.ndarray:
    """Concatenate raw updates from the final weight tensor and following tensors.

    For a model ending in a Linear layer, this includes its weights and bias.
    Keeping raw coordinates preserves detail in the output layer while using
    fewer features than the full update. Missing rounds are zero-filled.
    """
    # Include the final weight and any following bias, rather than only
    # the last tensor, which may contain just the output biases.
    shapes = layer_spec.shapes
    start = max((i for i, sh in enumerate(shapes) if len(sh) >= 2), default=len(shapes) - 1)
    names = layer_spec.names[start:]
    width = sum(layer_spec.sizes[start:])
    blocks = []
    for r in rounds:
        flat = observation.get(r)
        if flat is None:
            blocks.append(np.zeros(width, dtype=np.float32))
            continue
        layers = layer_spec.unflatten(np.asarray(flat, dtype=np.float32))
        blocks.append(np.concatenate([layers[n].ravel() for n in names]).astype(np.float32))
    return np.concatenate(blocks)


def make_features_full_raw(observation: dict[int, np.ndarray], layer_spec,
                           rounds: list[int]) -> np.ndarray:
    """Concatenate all raw update coordinates in the requested round order.

    This provides a high-dimensional control for feature comparisons. When the
    number of coordinates greatly exceeds the shadow sample count, inspect
    prediction scores for saturation. Missing rounds are zero-filled.
    """
    blocks = []
    for r in rounds:
        flat = observation.get(r)
        blocks.append(np.zeros(layer_spec.total, dtype=np.float32) if flat is None
                      else np.asarray(flat, dtype=np.float32))
    return np.concatenate(blocks)


def make_features_melis(observation: dict[int, np.ndarray], layer_spec,
                        rounds: list[int]) -> np.ndarray:
    """L2-normalise the concatenated magnitude-and-pooling feature vector.

    Normalising after `make_features_cnn` removes overall update scale while
    preserving relative magnitudes. Leave a zero vector unchanged.
    """
    v = make_features_cnn(observation, layer_spec, rounds)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v


#: Feature representations compared using the same captured client updates.
#: Keeping observations fixed isolates the effect of feature extraction.
FEATURISERS = {
    "summary-stat": make_features,
    "last-layer-raw": make_features_last_layer,
    "full-raw": make_features_full_raw,
    "melis": make_features_melis,
}


def property_input_columns(feature_names, attribute: str) -> set[int]:
    """Return indices of one-hot columns named `<attribute>=<value>`.

    Exclude all columns for the property in a direct-input ablation. For
    example, keeping either sex=Female or sex=Male retains the information
    encoded by the complementary pair.
    """
    prefix = f"{attribute}="
    return {i for i, n in enumerate(feature_names) if n.startswith(prefix)}


def _feature_width(layer_spec, exclude_inputs: set[int] | None = None) -> int:
    # Only add the input block when the first manifest entry is a weight.
    # If withholding leaves a bias first, it must not become an input block.
    if not layer_spec.shapes or len(layer_spec.shapes[0]) < 2:
        per_input = 0
    elif len(layer_spec.shapes[0]) == 2:
        per_input = layer_spec.shapes[0][1]
    else:
        per_input = layer_spec.sizes[0]
    if exclude_inputs:
        per_input -= len(exclude_inputs)
    return len(layer_spec.names) * len(_STATS) + per_input


@dataclass
class AttackData:
    X: list          # Feature vectors, or per-round update dictionaries when return_raw is set.
    y: list          # Binary property labels aligned with X.
    prevalence: list  # Property proportions aligned with X.
    groups: list = field(default_factory=list)  # Client IDs used to keep cross-validation groups separate.


# Shadow update collection

def harvest_shadow(data, cfg: RunConfig, seed: int, auxiliary_pool,
                   global_at_round: dict[int, list[np.ndarray]], layer_spec,
                   client_size: int, timings=None,
                   exclude_inputs: set[int] | None = None,
                   return_raw: bool = False,
                   shadow_epochs: int | None = None,
                   apply_mitigation: bool = False) -> AttackData:
    """Build shadow clients and collect their labelled updates or attack features.

    client_size is required so shadows use the target clients' dataset size.
    Otherwise update differences could reflect sample count instead of property.

    Replay global_at_round using the shared local-training routine and the
    configured optimiser settings. `shadow_epochs` can override the local epoch
    count. Hidden training mitigations are applied only when `apply_mitigation`
    is enabled; visible update transforms are applied in either case.

    With return_raw, AttackData.X holds per-round update dictionaries rather
    than feature vectors, allowing masking or multiple feature comparisons.
    """
    from .data import make_shadow_partitions

    shadows = make_shadow_partitions(data, auxiliary_pool, cfg.data, cfg.fl,
                                     cfg.attack.num_shadow_clients, seed,
                                     client_size=client_size)
    return harvest_partitions(data, cfg, seed, shadows, global_at_round, layer_spec,
                              timings=timings, phase="shadow_harvest",
                              exclude_inputs=exclude_inputs, return_raw=return_raw,
                              shadow_epochs=shadow_epochs,
                              apply_mitigation=apply_mitigation)


def harvest_partitions(data, cfg: RunConfig, seed: int, partitions,
                       global_at_round: dict[int, list[np.ndarray]], layer_spec,
                       timings=None, phase: str = "shadow_harvest",
                       exclude_inputs: set[int] | None = None,
                       return_raw: bool = False, seed_salt: int = 0,
                       shadow_epochs: int | None = None,
                       apply_mitigation: bool = False) -> AttackData:
    """Collect labelled updates or features from supplied client partitions.

    Shadow harvesting and validation use this shared replay path so model
    initialisation, training, and observation transforms stay consistent.
    `global_at_round` supplies the starting parameters for each replayed round.

    `return_raw` keeps update dictionaries in AttackData.X; otherwise X contains
    feature vectors. `seed_salt` separates replay seeds for validation.
    """
    from .fl import (compression_for, dp_for, get_parameters, hole_capture,
                     layer_names as _layer_names, local_train, mask_support_for,
                     withheld_names_for,
                     pick_device, set_parameters, sparsify_update,
                     weight_decay_for)
    from .models import build_model

    # Match the local training budget by default
    # Allow an explicit override
    # for experiments that vary shadow training.
    shadow_epochs = cfg.fl.local_epochs if shadow_epochs is None else shadow_epochs
    rounds = sorted(global_at_round)

    def one_client(s):
        """Replay one client's local training from each stored global model.

        Each local-training call receives a seed derived from the run, round,
        client ID, and seed salt.
        """
        idx = np.asarray(s.indices, dtype=np.int64)
        Xs, ys = data.X[idx], data.y[idx].astype(np.int64)
        obs: dict[int, np.ndarray] = {}
        for r in rounds:
            # By default, shadows omit hidden training mitigations. Transforms
            # visible in received updates still apply below, so shadow and
            # target observations use the same format.
            model = build_model(
                cfg.data, in_features=data.meta.in_features,
                # Enable dropout only for the explicit mitigation-aware comparison.
                dropout_p=(cfg.mitigation.dropout_p if apply_mitigation else None))
            model_names = _layer_names(model)
            set_parameters(model, global_at_round[r])
            # Match the target training device to avoid an extra numerical
            # difference between shadow and target updates.
            local_train(model, Xs, ys, epochs=shadow_epochs,
                        batch_size=cfg.fl.batch_size,
                        seed=seed * 7919 + r * 131 + s.client_id + seed_salt,
                        device=pick_device(cfg),
                        # The aware comparison also needs the configured weight decay.
                        weight_decay=(weight_decay_for(cfg) if apply_mitigation else 0.0),
                        # Apply DP-SGD only when replaying mitigation-aware training.
                        dp=(dp_for(cfg) if apply_mitigation else None))
            delta = [np.asarray(new) - np.asarray(old)
                     for new, old in zip(get_parameters(model), global_at_round[r])]
            # Compression is visible to the attacker, so apply it to shadows
            # even when hidden training mitigations are unknown.
            if compression_for(cfg):
                delta = sparsify_update(delta, compression_for(cfg))
            # Match withheld layers and public coordinate masks so shadow and
            # target updates expose the same coordinates.
            withheld = withheld_names_for(cfg)
            if withheld:
                keep = [i for i, n in enumerate(model_names) if n not in withheld]
                delta = [delta[i] for i in keep]
            support = mask_support_for(cfg, sum(np.asarray(d).size for d in delta))
            if support is not None:
                delta = hole_capture(delta, support)
            obs[r] = np.concatenate([d.ravel() for d in delta]).astype(np.float32)
        return (obs if return_raw else
                make_features(obs, layer_spec, rounds, exclude_inputs)), s

    ctx = timings.time(phase) if timings is not None else _null()
    with ctx:
        # Clients can be replayed independently. Limit PyTorch threads per
        # model in _map_shadow to avoid competing thread pools.
        results = _map_shadow(one_client, partitions)

    # Raw updates can be masked or converted to several feature
    # representations without repeating local training.
    return AttackData(
        X=[feat for feat, _ in results],
        y=[s.property_label for _, s in results],
        prevalence=[s.property_prevalence for _, s in results],
        groups=[s.client_id for _, s in results],
    )


def _map_shadow(fn, items, workers: int | None = None):
    """Run shadow harvesting in threads and preserve input order."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    import torch

    if workers is None:
        workers = max(1, min(16, (os.cpu_count() or 4) - 2))
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))
    finally:
        torch.set_num_threads(prev)


# Attack classifiers

class DeepSetsAttack:
    """Classify raw client updates using permutation-invariant unit embeddings.

    Each weight tensor contributes a set of output units. A unit's incoming
    weights and adjacent matching bias form one element. A shared network embeds
    elements within each set; mean pooling produces one vector per tensor and
    round, and a classifier combines those vectors.

    Federated clients start from shared global parameters, so corresponding
    units are already aligned. Pooling discards output-unit identity, which can
    remove information available to attacks that preserve raw coordinates.
    """

    def __init__(self, layer_spec, embed: int = 32, hidden: int = 64,
                 epochs: int = 60, lr: float = 1e-3, seed: int = 0):
        self.spec = layer_spec
        self.embed, self.hidden, self.epochs, self.lr, self.seed = embed, hidden, epochs, lr, seed
        self.net = None
        self.mu = self.sd = None

    def _units(self, X):
        """Group raw features into unit tensors for each weight tensor and round.

        Return arrays shaped (n_samples, n_units, element_width), appending the
        next tensor as a bias when its shape matches the number of output units.
        """
        import numpy as _np
        spec = self.spec
        out, i = [], 0
        shapes, names = spec.shapes, spec.names
        per_round = spec.total
        n_rounds = X.shape[1] // per_round
        for rd in range(n_rounds):
            base = rd * per_round
            off = 0
            for j, sh in enumerate(shapes):
                size = spec.sizes[j]
                if len(sh) >= 2:                      # Each output unit defines one set element.
                    w = X[:, base + off: base + off + size].reshape(-1, sh[0], size // sh[0])
                    b = None
                    if j + 1 < len(shapes) and len(shapes[j + 1]) == 1 and shapes[j + 1][0] == sh[0]:
                        bo = off + size
                        b = X[:, base + bo: base + bo + spec.sizes[j + 1]].reshape(-1, sh[0], 1)
                    out.append(_np.concatenate([w, b], axis=2) if b is not None else w)
                off += size
        return out

    def fit(self, X, y):
        import numpy as _np, torch, torch.nn as nn
        X = _np.asarray(X, dtype=_np.float32); y = _np.asarray(y)
        groups = self._units(X)
        self.mu = [g.mean((0, 1), keepdims=True) for g in groups]
        self.sd = [g.std((0, 1), keepdims=True) + 1e-8 for g in groups]
        torch.manual_seed(self.seed)

        dims = [g.shape[2] for g in groups]
        emb = nn.ModuleList([nn.Sequential(nn.Linear(d, self.hidden), nn.ReLU(),
                                           nn.Linear(self.hidden, self.embed), nn.ReLU())
                             for d in dims])
        head = nn.Sequential(nn.Linear(self.embed * len(dims), self.hidden), nn.ReLU(),
                             nn.Linear(self.hidden, 2))
        self.net = nn.ModuleDict({"emb": emb, "head": head})

        ts = [torch.from_numpy((g - m) / s) for g, m, s in zip(groups, self.mu, self.sd)]
        yt = torch.from_numpy(y.astype(_np.int64))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        lf = nn.CrossEntropyLoss()
        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            pooled = [e(t).mean(dim=1) for e, t in zip(emb, ts)]   # Average embeddings across output units.
            lf(head(torch.cat(pooled, dim=1)), yt).backward()
            opt.step()
        return self

    def predict_proba(self, X):
        import numpy as _np, torch
        groups = self._units(_np.asarray(X, dtype=_np.float32))
        ts = [torch.from_numpy((g - m) / s) for g, m, s in zip(groups, self.mu, self.sd)]
        self.net.eval()
        with torch.no_grad():
            pooled = [e(t).mean(dim=1) for e, t in zip(self.net["emb"], ts)]
            p = torch.softmax(self.net["head"](torch.cat(pooled, dim=1)), dim=1)[:, 1]
        return p.numpy()


class AttackModel:
    """Wrap a scikit-learn pipeline for binary property classification."""

    def __init__(self, cfg: AttackConfig):
        self.cfg = cfg
        self.pipe = None
        self.reg = None

    def _build(self):
        """Build preprocessing and the configured attack classifier.

        When enabled, take absolute values and then apply row-wise L2
        normalisation. Standardisation always precedes the classifier. The optional
        steps support comparisons with the Melis-style magnitude representation.
        """
        import numpy as _np
        from sklearn.ensemble import (HistGradientBoostingClassifier,
                                      RandomForestClassifier)
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler

        kind = self.cfg.attack_model
        if kind == "logreg":
            clf = LogisticRegression(max_iter=2000, C=1.0)
        elif kind == "mlp":
            clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=800,
                                early_stopping=False, random_state=0)
        elif kind == "gbdt":
            clf = HistGradientBoostingClassifier(random_state=0)
        elif kind == "rf":
            # Random-forest settings retained for the Melis comparison.
            clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                         min_samples_split=5, random_state=0)
        else:
            raise ValueError(kind)

        steps = []
        if getattr(self.cfg, "abs_features", False):
            steps.append(FunctionTransformer(_np.abs, feature_names_out="one-to-one"))
        if getattr(self.cfg, "l2_normalize", False):
            steps.append(Normalizer(norm="l2"))
        steps += [StandardScaler(), clf]
        return make_pipeline(*steps)

    def fit(self, data: AttackData):
        self.pipe = self._build()
        self.pipe.fit(np.asarray(data.X), np.asarray(data.y))
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(np.asarray(X))[:, 1]

def make_real_like_clients(data, cfg: RunConfig, seed: int, client_pool,
                           used_indices, auxiliary_pool, client_size: int,
                           max_clients: int | None = None,
                           task_validation=None, shadow_rows=None):
    """Build size-matched validation clients using the shared partitioning routine.

    When shadow training rows are known and nonempty, first try the union of
    unused client-pool rows, task-validation rows, and auxiliary rows after
    removing shadow training rows. Then try unused client-pool rows and the raw
    auxiliary pool as fallbacks. Warn if selected partitions overlap known
    shadow training rows.

    Each candidate must have estimated capacity for at least four clients.
    Returns (partitions, source), so callers can report which pool was used.
    Raises ValueError if no candidate can supply enough clients.
    """
    from .data import partition_clients

    # Prefer rows not used by shadow training so validation measures
    # transfer to unseen data.
    shadow = set(map(int, shadow_rows)) if shadow_rows is not None else set()
    pieces: list[np.ndarray] = []
    if client_pool is not None:
        pieces.append(np.setdiff1d(np.asarray(client_pool), np.asarray(used_indices)))
    if task_validation is not None:
        pieces.append(np.asarray(task_validation))
    if auxiliary_pool is not None:
        pieces.append(np.asarray(auxiliary_pool))

    candidates: list[tuple[np.ndarray, str]] = []
    if pieces and shadow:
        unseen = np.array(sorted(set(np.concatenate(pieces).tolist()) - shadow),
                          dtype=np.int64)
        candidates.append((unseen, "shadow_unseen(client_leftover+task_val+aux_leftover)"))
    # Try these pools if the unseen pool is unavailable or too small.
    # _warn_if_shadow_seen reports overlap in the selected partitions.
    if client_pool is not None:
        candidates.append(
            (np.setdiff1d(np.asarray(client_pool), np.asarray(used_indices)),
             "client_pool_leftover"))
    if auxiliary_pool is not None:
        candidates.append((np.asarray(auxiliary_pool), "auxiliary_pool"))
    cap = max_clients or cfg.fl.num_clients

    unseen_capacity = None
    for pool, source in candidates:
        n_f = int((data.prop[pool] == 1).sum())
        n_m = len(pool) - n_f
        # Estimate capacity using roughly equal total rows from each class
        # across the balanced high/low client population.
        feasible = min(int(n_f // (0.5 * client_size)), int(n_m // (0.5 * client_size)), cap)
        if source.startswith("shadow_unseen"):
            unseen_capacity = feasible
        if feasible >= 4:                      # Require at least four clients for this validation set.
            fl_cfg = type(cfg.fl)(**{**cfg.fl.__dict__, "num_clients": feasible})
            parts = partition_clients(data, pool, cfg.data, fl_cfg, seed + 7,
                                      fixed_client_size=client_size)
            _warn_if_shadow_seen(data, parts, shadow, source, cfg, client_size,
                                 cap, unseen_capacity)
            return parts, source
    raise ValueError(
        f"cannot build >=4 real-like validation clients of {client_size} rows "
        "from either the client-pool leftover or the auxiliary pool"
    )


def _warn_if_shadow_seen(data, parts, shadow_rows: set, source: str, cfg,
                         client_size: int, requested: int,
                         unseen_capacity: int | None) -> None:
    """Warn when validation partitions contain rows used for shadow training.

    Allow evaluation to continue when a clean pool cannot supply enough
    full-size clients, but make the overlap and available capacity explicit.
    Overlap can affect validation in either direction, so the resulting AUC
    should not be interpreted as an upper or lower bound (decision D35).
    """
    import warnings

    if not shadow_rows:
        return
    overlap = len({int(i) for p in parts for i in p.indices} & shadow_rows)
    if overlap == 0:
        return
    warnings.warn(
        f"real-like validation for dataset {cfg.data.dataset!r} fell back to a "
        f"SHADOW-SEEN pool ({source}): {overlap} of its rows were used in shadow "
        f"training, so validation is measured partly on data the attack already "
        f"learned. Requested up to {requested} validation clients of "
        f"{client_size} rows; the shadow-unseen pool could host only "
        f"{unseen_capacity if unseen_capacity is not None else 0}. "
        f"This figure is UNRELIABLE IN AN UNDETERMINED DIRECTION -- not a bound. "
        f"Contamination is not known to inflate: on CelebA it pushed the number "
        f"DOWN, so neither an upper nor a lower bound may be claimed from it.",
        RuntimeWarning, stacklevel=2,
    )


def real_like_validation(model: "AttackModel", val: AttackData) -> float:
    """Return attack AUC on separately constructed validation clients.

    This measures transfer beyond the shadow training population. Interpret it
    alongside the validation pool source and any shadow-row overlap warning.
    """
    from .metrics import score_attack

    return score_attack(np.asarray(val.y), model.predict_proba(np.asarray(val.X))).auc


def select_attack_model(shadow: AttackData, val: AttackData,
                        cfg: AttackConfig,
                        candidates=("logreg", "mlp", "gbdt")) -> tuple[str, dict]:
    """Select the candidate with the highest AUC on real-like validation clients.

    Train each candidate on the same shadow data. Return the selected model
    name and all validation scores; saturated shadow-validation scores are not
    used for selection.
    """
    scores: dict[str, float] = {}
    for kind in candidates:
        c = AttackConfig(**{**cfg.__dict__, "attack_model": kind})
        m = AttackModel(c).fit(shadow)
        scores[kind] = real_like_validation(m, val)
    best = max(scores, key=scores.get)
    return best, scores


def shadow_validation_auc_SATURATED(data: AttackData, cfg: AttackConfig,
                                    n_splits: int = 5) -> float:
    """Run grouped shadow-client cross-validation as a diagnostic only.

    Shadow clients can be easily separable at controlled property prevalences,
    so high shadow AUC does not establish transfer to real clients. Use
    real-like validation for model selection.

    Skip folds without both classes in training and validation. Return 0.5
    when there are too few groups or no usable folds.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    X, y = np.asarray(data.X), np.asarray(data.y)
    groups = np.asarray(data.groups if data.groups else range(len(y)))
    # Cap the fold count at the number of distinct shadow-client groups.
    n_splits = max(2, min(n_splits, len(np.unique(groups))))
    if len(np.unique(groups)) < 2:
        return 0.5
    aucs = []
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
            continue
        m = AttackModel(cfg).fit(AttackData(list(X[tr]), list(y[tr]), [], list(groups[tr])))
        aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])))
    return float(np.mean(aucs)) if aucs else 0.5


# Attack evaluation

def per_model_record(y_true, scored: dict) -> dict:
    """Store attack metrics and individual prediction scores for each model.

    Retaining scores allows later checks for constant or saturated predictions
    without rerunning shadow training. AUC alone does not reveal these cases.
    """
    from .metrics import score_attack as _score

    out = {}
    for kind, probs in scored.items():
        probs = np.asarray(probs, dtype=float)
        out[kind] = {**_score(np.asarray(y_true), probs).__dict__,
                     "scores": [float(v) for v in probs]}
    return out


def run_attack(cfg: RunConfig, store, data, seed: int, auxiliary_pool,
               global_at_round, partitions, timings=None,
               target_cid: int | None = None,
               exclude_inputs: set[int] | None = None,
               client_pool=None, task_validation=None) -> dict:
    """Train and evaluate primary and robustness attacks on individual clients.

    Build shadow features, fit both classifiers, evaluate validation clients,
    and score each observed target client. Results include model metrics,
    individual scores, validation provenance, and client counts. Pooling across
    seeds is handled upstream. Aggregate roles require separate builders.

    For the label_matched confound control, keep shadow training unchanged:
    targets have uniform sex prevalence and income-based pseudo-labels. This
    tests the same attack on a target population without the intended property
    contrast.
    """
    from .metrics import score_attack

    layer_spec = store.layer_spec()
    # Use evaluation checkpoints so capturing additional training rounds
    # does not change the attack's feature layout.
    rounds = scoring_checkpoints(cfg, store)

    client_size = len(partitions[0].indices)

    # Under partial participation, collect raw shadow updates so they can
    # be masked before feature extraction. At full participation, extract
    # features directly during harvesting.
    rate = float(getattr(cfg.fl, "participation_rate", 1.0))
    mask_shadows = rate < 1.0

    shadow = harvest_shadow(data, cfg, seed, auxiliary_pool, global_at_round,
                            layer_spec, timings=timings, exclude_inputs=exclude_inputs,
                            client_size=client_size, return_raw=mask_shadows)

    if mask_shadows:
        # Draw participation patterns using the registered seed policy, then
        # select updates with the same checkpoint helper used for targets.
        patterns = rate_drawn_patterns(len(shadow.X), store.captured_rounds(),
                                       rate=rate, seed=seed)
        masked, kept = mask_shadows_to_target_missingness(shadow.X, patterns, rounds)
        if not kept:
            raise ValueError(
                f"every one of {len(shadow.X)} shadows was left with nothing "
                f"observed at checkpoints {rounds} after masking at rate {rate}. "
                "A zero-filled shadow is a training example no client could have "
                "produced, so they are dropped rather than kept -- but dropping "
                "all of them means the rate and the checkpoints are incompatible.")
        shadow = AttackData(
            X=[make_features(m, layer_spec, rounds, exclude_inputs) for m in masked],
            y=[shadow.y[i] for i in kept],
            prevalence=[shadow.prevalence[i] for i in kept],
            groups=[shadow.groups[i] for i in kept],
        )

    # Fit both models on the same harvested features to check sensitivity
    # to classifier choice without repeating shadow training.
    primary_kind = cfg.attack.attack_model
    robustness_kind = ROBUSTNESS_MODEL if primary_kind != ROBUSTNESS_MODEL else "logreg"

    ctx = timings.time("attack_train") if timings is not None else _null()
    with ctx:
        models = {
            primary_kind: AttackModel(cfg.attack).fit(shadow),
            robustness_kind: AttackModel(
                AttackConfig(**{**cfg.attack.__dict__,
                                "attack_model": robustness_kind})).fit(shadow),
        }
    model = models[primary_kind]

    # Build validation clients separately from the evaluated target clients.
    used = [i for p in partitions for i in p.indices]
    # Recreate the seeded shadow partitions to identify training rows
    # that the preferred validation pool should exclude.
    from .data import make_shadow_partitions as _msp
    _shadow_rows = {int(i) for s_ in _msp(data, auxiliary_pool, cfg.data, cfg.fl,
                                          cfg.attack.num_shadow_clients, seed,
                                          client_size=client_size)
                    for i in s_.indices}
    try:
        val_parts, val_source = make_real_like_clients(
            data, cfg, seed, client_pool, used, auxiliary_pool, client_size,
            task_validation=task_validation, shadow_rows=_shadow_rows)
        val_data = harvest_partitions(data, cfg, seed, val_parts, global_at_round,
                                      layer_spec, timings=timings, phase="shadow_harvest",
                                      exclude_inputs=exclude_inputs, seed_salt=101)
        real_like_auc = real_like_validation(model, val_data)
        real_like_by_model = {k: real_like_validation(m, val_data)
                              for k, m in models.items()}
    except ValueError as exc:
        # Keep the attack results if validation construction or scoring fails.
        # Record the reason and leave validation metrics unset.
        val_parts, val_source = [], f"unavailable: {exc}"
        real_like_auc = None
        real_like_by_model = {k: None for k in models}
    # Retain shadow cross-validation as a diagnostic, not a selection metric.
    shadow_val_auc = shadow_validation_auc_SATURATED(shadow, cfg.attack)

    observations = observe(store, cfg.attack.role, cfg.attack.coalition_size,
                           target_cid, rounds)
    by_cid = {p.client_id: p for p in partitions}
    keys = sorted(observations, key=lambda k: int(k))

    X_t = np.stack([make_features(observations[k], layer_spec, rounds, exclude_inputs)
                    for k in keys])
    y_t = np.array([by_cid[int(k)].property_label for k in keys])
    prev_t = np.array([by_cid[int(k)].property_prevalence for k in keys])

    # Derive expected width from configured checkpoints to catch features
    # that include unintended rounds, even if shadow and target widths agree.
    assert_feature_width_for_checkpoints(
        int(X_t.shape[1]), len(scoring_checkpoints(cfg, store)),
        _feature_width(layer_spec, exclude_inputs))

    # Equal widths can still hide different missing-round patterns.
    # Compare zero fractions before evaluating the target features.
    assert_matched_support(np.asarray(shadow.X, dtype=float), X_t, cfg.attack.role)

    by_model = {}
    for kind, m in models.items():
        pr = m.predict_proba(X_t)
        # Keep individual scores so constant or saturated predictions can
        # be diagnosed from saved results.
        by_model[kind] = {**score_attack(y_t, pr).__dict__,
                          "scores": [float(v) for v in pr],
                          "real_like_validation_auc": real_like_by_model.get(kind),
                          "role": "primary" if kind == primary_kind else "robustness"}
    probs = model.predict_proba(X_t)
    score = score_attack(y_t, probs)

    return {
        "attack": score.__dict__,
        "attack_model": primary_kind,
        "attack_by_model": by_model,
        "attack_real_like_validation_auc": real_like_auc,
        "real_like_validation_source": val_source,
        "n_real_like_validation_clients": len(val_parts),
        "shadow_validation_auc_saturated": shadow_val_auc,
        "n_target_clients": len(keys),
        "n_shadow_clients": len(shadow.y),
        "per_client": [
            {"client_id": int(k), "property_label": int(lbl),
             "property_prevalence": float(pv), "score": float(pr)}
            for k, lbl, pv, pr in zip(keys, y_t, prev_t, probs)
        ],
    }


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

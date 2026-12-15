"""Run federations, evaluate attacks and utility and save results

run executes one configuration and seed
run_config repeats the configured seeds, summarizes metrics, and writes JSON results
"""

from __future__ import annotations

import json
import contextlib
import os
import statistics
import shutil
import tempfile
from dataclasses import asdict

import numpy as np

from . import attack, capture, cost, data as data_mod, fl, metrics, mitigations
from .config import RunConfig

# minimum distinct seed count
REQUIRED_SEEDS = 5


def sparse_accounting_for(kind: str) -> bool:
    """use index-value payload accounting for the compression mitigation"""
    return kind == "compression"


@contextlib.contextmanager
def _scratch_cache(cache_root: str | None):
    """Yield a cache directory, creating a temporary one if no path is supplied

    Delete only the directory created here, including when the run fails
    Ignore cleanup errors so they do not hide an error from the run
    """
    owned = cache_root is None
    tmp = tempfile.mkdtemp(prefix="piafl-cache-") if owned else cache_root
    try:
        yield tmp
    finally:
        if owned:
            shutil.rmtree(tmp, ignore_errors=True)


def run(cfg: RunConfig, seed: int, cache_root: str | None = None) -> dict:
    """execute one configuration and seed, returning attack, utility, and cost results"""
    from .models import build_model

    timings = cost.Timings()
    context = cost.RunContext.capture()

    # set seeds before partitioning, model initialization, and client selection
    set_all_seeds(seed)

    dataset = data_mod.load_dataset(cfg.data)
    splits = data_mod.make_splits(dataset, cfg.data, seed)
    partitions = data_mod.partition_clients(dataset, splits.client_pool, cfg.data,
                                            cfg.fl, seed,
                                            fixed_client_size=cfg.data.fixed_client_size)

    leaky = None
    if cfg.mitigation.kind == "selective_sharing":
        with timings.time("leakage_probe"):
            leaky = mitigations.score_layer_leakage(None, None, None)
    mit = mitigations.build_mitigation(cfg.mitigation, leaky_layers=leaky)
    if not mitigations.is_runnable(mit):
        raise NotImplementedError(
            f"mitigation {cfg.mitigation.kind!r} is not wired yet: it needs an "
            "update transform, and transform_update still raises. Dropout is "
            "runnable because it acts on the model, not on the wire."
        )

    store = capture.ObservationStore.for_run(cfg, seed)

    with _scratch_cache(cache_root) as tmp:
        set_all_seeds(seed)
        fed = fl.run_federation(cfg, dataset, partitions, store, seed,
                                cache_dir=os.path.join(tmp, f"seed{seed}"),
                                timings=timings)

        # verify the recorded participant count for every round before scoring
        fl.assert_participation_per_round(fed.participants_per_round, cfg)

        set_all_seeds(seed)
        result = attack.run_attack(cfg, store, dataset, seed, splits.auxiliary_pool,
                                   fed.global_at_round, partitions, timings=timings,
                                   client_pool=splits.client_pool,
                                   task_validation=splits.task_validation)

        # evaluate held-out utility using the global sent at the last scored checkpoint
        model = build_model(cfg.data, in_features=dataset.meta.in_features,
                            dropout_p=cfg.mitigation.dropout_p)
        _ckpts = attack.scoring_checkpoints(cfg, store)
        _params = (fed.global_at_round or {}).get(_ckpts[-1]) if _ckpts else None
        if _params is None:
            # label the fallback so final-model utility can be distinguished in saved results
            _params, utility_convention = fed.final_parameters, "B_final_parameters_FALLBACK"
        else:
            utility_convention = "A_last_scored_checkpoint"
        fl.set_parameters(model, _params)
        test_idx = splits.held_out_test
        utility = metrics.score_utility(model, dataset.X[test_idx], dataset.y[test_idx])

        # estimate communication from the first client in the latest captured round
        # use final global parameters if no client update is available
        shared = fed.final_parameters
        _scored = store.captured_rounds()
        if _scored:
            _pc = store.load_round(_scored[-1])
            if _pc:
                shared = [next(iter(_pc.values()))]
        params_total = int(sum(np.asarray(a).size for a in shared))
        run_cost = cost.RunCost(
            communication=cost.measure_communication(
                shared, params_total,
                # charge sparse indices only when compression actually removes coordinates
                sparse=(sparse_accounting_for(cfg.mitigation.kind)
                        and fl.compression_for(cfg) > 0)),
            timings=timings,
            context=context,
        )

        # derive per-seed leakage from client scores and the configured prevalence pair
        # ranking uses the known balanced class count rather than a 0.5 score cutoff
        per_client = result.get("per_client") or []
        if per_client:
            y = np.asarray([c["property_label"] for c in per_client])
            s = np.asarray([c["score"] for c in per_client])
            nl = metrics.n_leaked_from_scores(y, s, cfg.data.prevalence_low,
                                              cfg.data.prevalence_high)
            result.setdefault("attack", {}).update({
                "n_leaked": nl["n_leaked"],
                "n_leaked_is_lower_bound": int(nl["is_lower_bound"]),
                "distinguishing_accuracy": nl["distinguishing_accuracy"],
            })

        return {
            "seed": seed,
            "config_name": cfg.name,
            "partition_mode": cfg.data.partition_mode,
            **result,
            "utility": utility.__dict__,
            "utility_convention": utility_convention,
            "cost": run_cost.to_dict(),
            "rounds": fed.rounds_run,
            "scored_rounds": store.captured_rounds(),
            # keep per-round counts so one short round cannot be hidden by an average
            "participants_per_round": {int(r): int(c) for r, c
                                       in sorted(fed.participants_per_round.items())},
            "participation_expected": fl.expected_participants(cfg),
        }


def run_config(cfg: RunConfig, debug: bool = False) -> dict:
    """run the configured seeds, save individual and summary results, and return the summary"""
    per_seed = [run(cfg, s) for s in cfg.eval.seeds]
    summary = _aggregate(per_seed, debug=debug)
    _write_results(cfg, per_seed, summary)
    return summary


def _aggregate(per_seed: list[dict], debug: bool = False) -> dict:
    """Summarize available metrics with their mean and population standard deviation

    Require at least REQUIRED_SEEDS distinct seed values unless debug is enabled
    Skip missing or nonnumeric metric values
    """
    seeds = sorted({r["seed"] for r in per_seed})
    if len(seeds) < REQUIRED_SEEDS and not debug:
        raise ValueError(
            f"refusing to aggregate {len(seeds)} seed(s) {seeds}: reported results "
            f"require the complete {REQUIRED_SEEDS}-seed set (invariant #4). "
            "Pass debug=True for a development run — its output is not citable."
        )

    def collect(path: tuple[str, ...]) -> list[float]:
        out = []
        for r in per_seed:
            node = r
            for key in path:
                node = node.get(key) if isinstance(node, dict) else None
                if node is None:
                    break
            if isinstance(node, (int, float)):
                out.append(float(node))
        return out

    metric_paths = [
        ("attack", "auc"), ("attack", "accuracy"), ("attack", "f1"),
        # average per-seed leakage estimates because estimating from pooled
        # predictions gives a different quantity
        ("attack", "n_leaked"), ("attack", "distinguishing_accuracy"),
        ("attack", "majority_baseline"), ("attack_real_like_validation_auc",),
        ("attack_by_model", "logreg", "auc"), ("attack_by_model", "mlp", "auc"),
        ("shadow_validation_auc_saturated",),
        ("utility", "test_accuracy"), ("utility", "balanced_accuracy"),
        ("utility", "macro_f1"), ("utility", "task_auc"), ("utility", "task_loss"),
    ]
    summary: dict = {"n_seeds": len(seeds), "seeds": seeds, "debug": debug}
    for path in metric_paths:
        vals = collect(path)
        if vals:
            summary[".".join(path)] = {
                "mean": statistics.fmean(vals),
                "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            }
    summary["cost"] = _aggregate_cost(per_seed)
    return summary


def _aggregate_cost(per_seed: list[dict], baseline: dict | None = None) -> dict:
    """Combine communication estimates, timings, and hardware context across seeds

    Require identical nonempty communication records
    Summarize phase timings with their mean and population standard deviation
    """
    comms = [r["cost"]["communication"] for r in per_seed if r.get("cost")]
    comms = [c for c in comms if c]
    if comms and any(c != comms[0] for c in comms):
        raise ValueError(
            "communication cost differs across seeds; it is deterministic, so "
            "this means the mitigation is not applying uniformly"
        )

    phases: dict[str, list[float]] = {}
    for r in per_seed:
        for phase, secs in r.get("cost", {}).get("timings", {}).get("seconds", {}).items():
            phases.setdefault(phase, []).append(float(secs))

    out = {
        "communication": comms[0] if comms else None,
        "timings_seconds": {
            p: {"mean": statistics.fmean(v),
                "std": statistics.pstdev(v) if len(v) > 1 else 0.0}
            for p, v in phases.items()
        },
        "contexts": [r["cost"]["context"] for r in per_seed if r.get("cost")],
    }
    if baseline:
        out["relative_overhead"] = cost.relative_overhead(
            {p: v["mean"] for p, v in out["timings_seconds"].items()}, baseline
        )
    return out


def _write_results(cfg: RunConfig, per_seed: list[dict], summary: dict) -> None:
    """save the resolved config and results as JSON under the configuration name"""
    out = os.path.join(cfg.eval.results_dir, cfg.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2, default=str)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"per_seed": per_seed, "summary": summary}, f, indent=2, default=str)


def set_all_seeds(seed: int) -> None:
    """seed Python, NumPy, and PyTorch generators, including CUDA when available"""
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

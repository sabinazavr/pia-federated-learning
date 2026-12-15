"""Read stored attack scores from aware and unaware results

Use saved scores
"""

from __future__ import annotations

import numpy as np


def scores_of(record: dict, model: str) -> list[float]:
    """Return per-client scores for the requested model

    Read scores_<model> first, then attack_by_model[model]["scores"]
    Raise KeyError if neither format contains scores
    """
    aware_key = f"scores_{model}"
    if aware_key in record:                       # aware format from harnesses/_aware.py
        return list(record[aware_key])
    by_model = record.get("attack_by_model") or {}
    entry = by_model.get(model) or {}
    if "scores" in entry:                         # unaware format from attack.run_attack
        return list(entry["scores"])
    raise KeyError(
        f"record carries no per-client scores for {model!r}. Distinct-score "
        "counts must be read from disk, never inferred -- see the module "
        "docstring for what that cost last time."
    )


def distinct_scores(record: dict, model: str) -> int:
    """count distinct stored scores after rounding to 10 decimal places"""
    return int(len(np.unique(np.round(np.asarray(scores_of(record, model), dtype=float), 10))))

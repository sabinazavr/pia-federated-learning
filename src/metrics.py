"""
Attack scores include AUC, accuracy, F1, and majority-class accuracy
Task utility includes loss and metrics that account for class imbalance

Leakage estimates use distinguishing accuracy and the two property
proportions following Suri & Evans, Theorem 4.2
Additional helpers summarize per-seed leakage and paired experimental results
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AttackScore:
    auc: float
    accuracy: float
    f1: float
    majority_baseline: float      # accuracy from always predicting the most frequent label


@dataclass
class UtilityScore:
    """Task-model loss and classification metrics

    For imbalanced tasks, majority-class predictions can achieve high accuracy
    Use balanced accuracy, macro-F1, and task AUC alongside ordinary accuracy
    when comparing privacy and utility
    """

    test_accuracy: float
    task_loss: float
    balanced_accuracy: float = 0.0
    macro_f1: float = 0.0
    task_auc: float = 0.0


def score_attack(y_true, y_prob) -> AttackScore:
    """Score binary property predictions against their majority-class baseline

    Labels are 0 or 1 and probabilities refer to class 1
    Accuracy and F1 use a fixed probability threshold of 0.5
    AUC uses the probability ranking and returns NaN if only one class is present
    This function does not score continuous prevalence predictions
    """
    import numpy as np
    from sklearn.metrics import f1_score, roc_auc_score

    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    # keep undefined single-class AUC separate from measured chance performance
    # using 0.5 here would turn missing AUC measurements into chance results
    # when summarizing across federations
    auc = (float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1
           else float("nan"))

    score = AttackScore(
        auc=auc,
        accuracy=float((y_pred == y_true).mean()),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        majority_baseline=majority_baseline(y_true),
    )
    return score


def score_utility(model, X, y, batch_size: int = 1024, device=None) -> UtilityScore:
    """Evaluate a binary task model in batches and return loss and utility metrics

    The model must return two-class logits for nonempty input arrays
    Use class-1 softmax probabilities with a 0.5 classification threshold
    Report mean cross-entropy, accuracy, balanced accuracy, macro-F1, and AUC
    Task AUC falls back to 0.5 when the labels contain only one class

    Move the model to the requested device, using CPU by default, and leave it
    in evaluation mode on that device
    """
    import numpy as np
    import torch
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

    device = torch.device("cpu") if device is None else torch.device(device)
    model = model.to(device)
    model.eval()
    losses, probs = [], []
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for start in range(0, len(y), batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[start:start + batch_size]))
            yb = torch.from_numpy(np.ascontiguousarray(y[start:start + batch_size])).long()
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            losses.append(float(loss_fn(logits, yb)))
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

    p = np.concatenate(probs)
    y = np.asarray(y).ravel()
    pred = (p >= 0.5).astype(int)

    return UtilityScore(
        test_accuracy=float((pred == y).mean()),
        task_loss=float(sum(losses) / max(len(y), 1)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        task_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5,
    )


def distinguishing_accuracy(y_true, y_score, high_fraction: float = 0.5) -> float:
    """Classify the highest-scoring clients using the known high-class fraction

    Predict k clients as high, using ceil(N / 2) for the balanced design so an
    odd client count matches the partitioner's extra high client
    For other fractions, use round(N * high_fraction), clamped to [0, N]

    The class count comes from the design, not the evaluation labels
    This avoids relying on a fixed probability threshold for uncalibrated scores
    Tied scores keep their input order, so ordering can affect tied predictions
    Return 0.0 when there are no labels
    """
    import numpy as np

    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()
    n = len(y_true)
    if n == 0:
        return 0.0

    # match the partitioner's extra high client for odd balanced cohorts
    # ordinary rounding would assign only two high predictions when N is five
    k = int(np.ceil(n * high_fraction)) if high_fraction == 0.5 else int(round(n * high_fraction))
    k = max(0, min(n, k))
    pred = np.zeros(n, dtype=int)
    if k > 0:
        # preserve input order for tied scores so repeated calls choose the same clients
        pred[np.argsort(-y_score, kind="stable")[:k]] = 1
    return float((pred == y_true).mean())


def n_leaked_from_scores(y_true, y_score, alpha_0: float, alpha_1: float,
                         high_fraction: float = 0.5) -> dict:
    """Estimate sample-equivalent leakage from design-based distinguishing accuracy

    Fold accuracy below 0.5 to account for an inverted predictor
    If the folded accuracy is perfect and N > 1, use 1 - 1/N as a finite-sample
    reporting convention and set is_lower_bound
    For N <= 1, the perfect value is not capped and can still produce infinity

    Return the leakage estimate, original distinguishing accuracy, accuracy used,
    point count, and cap flag
    The flag records the reporting convention rather than a confidence interval
    """
    import numpy as np

    y_true = np.asarray(y_true).ravel()
    n = len(y_true)
    acc = distinguishing_accuracy(y_true, y_score, high_fraction)

    # fold before checking perfection so accuracy zero receives the same
    # finite-sample treatment as accuracy one
    acc_folded = max(acc, 1.0 - acc)
    lower_bound = acc_folded >= 1.0
    acc_used = (1.0 - 1.0 / n) if (lower_bound and n > 1) else acc_folded
    return {
        "n_leaked": n_leaked_binary(acc_used, alpha_0, alpha_1),
        "distinguishing_accuracy": acc,
        "accuracy_used": acc_used,
        "is_lower_bound": bool(lower_bound),
        "n_points": int(n),
    }


def paired_difference(unaware, aware, conf: float = 0.95) -> dict:
    """Summarize paired differences aware - unaware with a Student-t interval

    Supply aligned one-dimensional arrays with one result per seed in each arm
    Pairing accounts for shared seed and target-draw effects through their
    within-pair differences
    See tests/test_paired_awareness.py for the experiment pairing checks

    conf is the requested confidence level
    With one pair or zero observed variance, both interval endpoints equal
    the mean rather than providing a separate uncertainty estimate
    Return the mean, interval, per-seed differences, and whether it covers zero
    """
    import numpy as np
    from scipy import stats

    d = np.asarray(aware, dtype=float) - np.asarray(unaware, dtype=float)
    n = int(d.size)
    mean = float(d.mean())
    if n < 2 or d.std(ddof=1) == 0:
        lo = hi = mean
    else:
        lo, hi = stats.t.interval(conf, n - 1, loc=mean, scale=stats.sem(d))
    return {"mean": mean, "ci": (float(lo), float(hi)), "n": n,
            "per_seed": [float(v) for v in d],
            "covers_zero": bool(lo <= 0.0 <= hi)}


def aggregate_n_leaked(seed_blocks, alpha_0: float, alpha_1: float) -> dict:
    """Compute leakage separately for each seed, then summarize across seeds

    seed_blocks contains (labels, scores) pairs, one per seed
    Use the default balanced high-class fraction for each estimate
    Return per-seed values, their mean and population standard deviation,
    the seed count, and whether any estimate has a lower-bound flag

    The leakage formula is nonlinear in accuracy, so this differs from applying
    it once to pooled predictions
    """
    import numpy as np

    per = [n_leaked_from_scores(y, s, alpha_0, alpha_1)["n_leaked"]
           for y, s in seed_blocks]
    flags = [n_leaked_from_scores(y, s, alpha_0, alpha_1)["is_lower_bound"]
             for y, s in seed_blocks]
    return {"per_seed": per, "mean": float(np.mean(per)), "std": float(np.std(per)),
            "n_seeds": len(per), "any_lower_bound": bool(any(flags))}


def n_leaked_binary(omega: float, alpha_0: float, alpha_1: float) -> float:
    """Convert binary distinguishing accuracy to sample-equivalent leakage

    Uses Suri & Evans, Theorem 4.2, with accuracy w and property proportions a0, a1

        log(4*w*(1-w)) / log(max(lo/hi, (1-hi)/(1-lo)))

    where lo = min(a0, a1) and hi = max(a0, a1)
    Under the theorem's assumptions, the result expresses attack strength as
    the number of directly observed records needed for comparable distinction

    Fold accuracy below chance to its inverted value
    Return infinity for identical proportions or perfect folded accuracy
    Use the one-record convention for disjoint support after those checks
    Raise ValueError if accuracy or either proportion is outside [0, 1]
    """
    import math

    if not (0.0 <= omega <= 1.0):
        raise ValueError(f"distinguishing accuracy must be in [0, 1], got {omega}")
    for a in (alpha_0, alpha_1):
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"proportions must be in [0, 1], got {a}")

    omega = max(omega, 1.0 - omega)          # account for an inverted predictor
    lo, hi = min(alpha_0, alpha_1), max(alpha_0, alpha_1)

    if lo == hi:
        return math.inf                       # identical property proportions
    if omega >= 1.0:
        return math.inf                       # perfect folded accuracy

    ratio = max(lo / hi if hi > 0 else 0.0,
                (1.0 - hi) / (1.0 - lo) if lo < 1.0 else 0.0)
    if ratio <= 0.0:
        # use the one-record convention for disjoint support
        return 1.0
    denom = math.log(ratio)
    if denom == 0.0:
        return math.inf
    return math.log(4.0 * omega * (1.0 - omega)) / denom


def majority_baseline(y_true) -> float:
    """Return the accuracy of always predicting the most frequent label

    Return 0.0 for an empty label array
    """
    import numpy as np

    y_true = np.asarray(y_true).ravel()
    if y_true.size == 0:
        return 0.0
    _, counts = np.unique(y_true, return_counts=True)
    return float(counts.max() / y_true.size)

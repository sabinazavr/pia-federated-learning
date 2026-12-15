"""Mitigation settings, update transforms, and layer-leakage scoring

DP-SGD, dropout, and L2 regularization are applied through local training
"""

from __future__ import annotations

import numpy as np

from .config import MitigationConfig


class Mitigation:
    """shared update and aggregation hooks that leave inputs unchanged by default"""

    def transform_update(self, update, *, model=None, round: int = 0):
        """return the update unchanged unless a subclass overrides this hook"""
        return update

    def on_aggregate(self, per_client_updates):
        """return client updates unchanged unless a subclass overrides this hook"""
        return per_client_updates


class NoMitigation(Mitigation):
    pass


# baseline mitigations

class DPSGD(Mitigation):
    """Hold DP-SGD settings for use during local training

    Per-example clipping and noise are applied through Opacus in fl.local_train
    The update-transform hook below is unimplemented
    """

    def __init__(self, cfg: MitigationConfig):
        self.cfg = cfg

    def transform_update(self, update, *, model=None, round: int = 0):
        raise NotImplementedError


class Compression(Mitigation):
    """keep the largest update coordinates by magnitude and zero the rest"""

    def __init__(self, cfg: MitigationConfig):
        self.ratio = cfg.compression_ratio

    def transform_update(self, update, *, model=None, round: int = 0):
        from .fl import sparsify_update

        return sparsify_update(update, self.ratio or 0.0)


class AggregateOnly(Mitigation):
    """marker for aggregate-only server access, excluded by is_runnable"""


class DropoutL2(Mitigation):
    """hold dropout and L2 settings applied to the model and optimizer during training"""

    def __init__(self, cfg: MitigationConfig):
        self.cfg = cfg


# layer-based withholding

class SelectiveSharing(Mitigation):
    """Zero weight updates selected from a supplied layer ranking

    num_layers_withheld sets how many names to take from leaky_layers
    """

    def __init__(self, cfg: MitigationConfig, leaky_layers: list[str]):
        self.cfg = cfg
        self.leaky_layers = leaky_layers  # layer names in descending leakage order

    def transform_update(self, update, *, model=None, round: int = 0, names=None):
        """Zero selected weight tensors while retaining the update's tensor layout

        names must match the order of update tensors
        Only selected arrays with more than one dimension are zeroed
        One-dimensional biases remain unchanged
        Return the original update when no layers are selected
        """
        k = int(self.cfg.num_layers_withheld or 0)
        if k <= 0 or not self.leaky_layers:
            return update                      # preserve the baseline when no layers are selected
        drop = set(self.leaky_layers[:k])
        if names is None:
            # require names to avoid withholding the wrong tensors by position
            raise ValueError(
                "selective sharing needs the layer NAMES to know what to withhold; "
                "pass names=layer_names(model)")
        out = []
        for name, arr in zip(names, update):
            a = np.asarray(arr)
            out.append(np.zeros_like(a) if (name in drop and a.ndim > 1) else a)
        return out


class FixedWithholding(Mitigation):
    """Remove tensors whose names were configured in advance

    Return the remaining tensors and their names so callers can update the manifest
    Tensor names and update arrays must follow the same order
    """

    def __init__(self, cfg: MitigationConfig):
        self.cfg = cfg
        self.withheld = tuple(getattr(cfg, "withhold_layers", ()) or ())

    def transform_update(self, update, *, model=None, round: int = 0, names=None):
        if names is None:
            raise ValueError(
                "fixed withholding needs the layer NAMES: guessing by position is "
                "how a mitigation silently withholds the wrong tensor")
        keep = [(n, a) for n, a in zip(names, update) if n not in self.withheld]
        return [a for _, a in keep], [n for n, _ in keep]


class RandomMask(Mitigation):
    """Withhold randomly chosen coordinates across the flattened update

    For a count-matched comparison with FixedWithholding, set mask_coordinates
    to the number of coordinates in the withheld tensors
    Draw across the full update so the control does not simply select those tensors

    A fixed mask_seed and update size produce the same positions on each call
    Use the same settings for clients and shadows to match their observations
    The update transform marks withheld coordinates with NaN rather than zero
    """

    def __init__(self, cfg: MitigationConfig):
        self.cfg = cfg
        self.count = int(getattr(cfg, "mask_coordinates", None) or 0)
        self.seed = getattr(cfg, "mask_seed", None)

    def support(self, total: int) -> np.ndarray:
        """Return a boolean mask with True at withheld coordinates

        Use the configured count and seed to reproduce the mask without transmitting it
        Return an all-False mask when the count is zero
        Raise ValueError if the count exceeds total or a nonzero mask has no seed
        """
        if not self.count:
            return np.zeros(total, dtype=bool)
        if self.count > total:
            raise ValueError(
                f"mask of {self.count} coordinates exceeds the update's {total}")
        if self.seed is None:
            raise ValueError(
                "random_mask needs an explicit mask_seed: an unseeded mask is a "
                "different intervention on every client and every round")
        rng = np.random.default_rng(int(self.seed))
        idx = rng.choice(total, size=self.count, replace=False)
        m = np.zeros(total, dtype=bool)
        m[idx] = True
        return m

    def transform_update(self, update, *, model=None, round: int = 0, names=None):
        """Copy tensors and mark withheld coordinates with NaN, preserving their shapes

        Return the modified tensors and supplied names, or None when names are absent
        Feature extraction can exclude the missing coordinates from its statistics
        """
        sizes = [int(np.asarray(a).size) for a in update]
        m = self.support(sum(sizes))
        out, at = [], 0
        for a, n in zip(update, sizes):
            arr = np.asarray(a, dtype=np.float32).copy()
            arr.reshape(-1)[m[at:at + n]] = np.nan
            out.append(arr)
            at += n
        return out, list(names) if names is not None else None


def score_layer_leakage(names, updates, labels, seed: int = 0,
                        per_input: bool = False) -> list[tuple[str, float]]:
    """Rank weight tensors by how well their updates predict the binary property

    Supply a nonempty sequence of updates with a consistent tensor order,
    matching tensor names, and one label per update
    Use six summary statistics per tensor and cross-validated logistic regression
    Return (name, AUC) pairs sorted by score
    Use NaN when either class has fewer than two samples

    By default, every weight tensor receives the same feature representation
    per_input adds column norms only for the first weight tensor, allowing a
    comparison with the attack's asymmetric feature representation
    seed controls the shuffled stratified folds
    """
    import numpy as _np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .attack import _layer_stats

    y = _np.asarray(labels)
    weight_idx = [j for j, u in enumerate(updates[0]) if _np.asarray(u).ndim > 1]
    first_weight = weight_idx[0] if weight_idx else None

    out = []
    for j in weight_idx:
        feats = []
        for u in updates:
            arr = _np.asarray(u[j])
            row = list(_layer_stats(arr))
            if per_input and j == first_weight:
                # add per-input norms only for the first weight tensor
                flat = arr.reshape(arr.shape[0], -1)
                row += list(_np.linalg.norm(flat, axis=0))
            feats.append(row)
        X = _np.asarray(feats, dtype=float)
        n_splits = min(5, int(min((y == 0).sum(), (y == 1).sum())))
        if n_splits < 2:
            out.append((names[j], float("nan")))
            continue
        pipe = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, C=1.0))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        pr = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        out.append((names[j], float(roc_auc_score(y, pr))))
    return sorted(out, key=lambda t: -t[1])


def is_runnable(mit: Mitigation) -> bool:
    """Return whether the experiment runner enables this mitigation type

    Training-time controls use fl.local_train
    """
    if isinstance(mit, NoMitigation):
        return True
    # include training-time controls even when their update hook is unused
    return isinstance(mit, (DropoutL2, Compression, DPSGD, SelectiveSharing,
                            FixedWithholding, RandomMask))


def build_mitigation(cfg: MitigationConfig, **ctx) -> Mitigation:
    kind = cfg.kind
    if kind == "none":
        return NoMitigation()
    if kind == "dp_sgd":
        return DPSGD(cfg)
    if kind == "compression":
        return Compression(cfg)
    if kind == "aggregate_only":
        return AggregateOnly()
    if kind == "dropout":
        return DropoutL2(cfg)
    if kind == "fixed_withholding":
        return FixedWithholding(cfg)
    if kind == "random_mask":
        return RandomMask(cfg)
    if kind == "selective_sharing":
        return SelectiveSharing(cfg, leaky_layers=ctx.get("leaky_layers", []))
    raise ValueError(kind)

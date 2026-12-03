"""Dataset loading, disjoint data pools, and property-controlled client partitions

Census-Income (KDD), UCI 117, contains 299,285 raw records
The task is income above 50K and the property is each client's female share
This is the Census-KDD dataset, separate from the smaller Adult dataset
CelebA uses the same containers with flattened images and a Smiling task

For Census, remove the survey instance weight before building model inputs
Optional deduplication compares feature rows before sex-input removal
This reduces repeated row content that could otherwise span data pools
The task is imbalanced, so utility evaluation should include balanced
accuracy or macro-F1 alongside ordinary accuracy
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig, FLConfig

# dataset constants and cache sizes

EXPECTED_RECORDS = 299_285
# expected image count for the 12-shard CelebA cache
# see scratch/celeba_rebuild.py for preparation
EXPECTED_CELEBA_IMAGES = 102_804
# validate counts by filename so both the 12-shard and older 4-shard
# caches remain usable while incomplete copies are rejected
# unknown filenames use EXPECTED_CELEBA_IMAGES
KNOWN_CELEBA_CACHES = {
    "celeba_32_v2.npz": 102_804,      # 12-shard cache
    "celeba_32.npz": 34_268,          # older 4-shard cache
}
INSTANCE_WEIGHT_COLUMN = "instance weight"
TARGET_COLUMN = "income_label"

# the 40 model attributes in raw-file order, following the UCI names file
ATTRIBUTE_NAMES: tuple[str, ...] = (
    "age", "class of worker", "detailed industry recode",
    "detailed occupation recode", "education", "wage per hour",
    "enroll in edu inst last wk", "marital stat", "major industry code",
    "major occupation code", "race", "hispanic origin", "sex",
    "member of a labor union", "reason for unemployment",
    "full or part time employment stat", "capital gains", "capital losses",
    "dividends from stocks", "tax filer stat", "region of previous residence",
    "state of previous residence", "detailed household and family stat",
    "detailed household summary in household", "migration code-change in msa",
    "migration code-change in reg", "migration code-move within reg",
    "live in this house 1 year ago", "migration prev res in sunbelt",
    "num persons worked for employer", "family members under 18",
    "country of birth father", "country of birth mother",
    "country of birth self", "citizenship", "own business or self employed",
    "fill inc questionnaire for veteran's admin", "veterans benefits",
    "weeks worked in year", "year",
)

# zero-based raw-file position where the survey weight is inserted
_WEIGHT_POSITION = 24

# continuous attributes to standardize rather than one-hot encode
CONTINUOUS_ATTRIBUTES = frozenset({
    "age", "wage per hour", "capital gains", "capital losses",
    "dividends from stocks", "num persons worked for employer",
    "weeks worked in year",
})

PROPERTY_COLUMN = "sex"
PROPERTY_POSITIVE_VALUE = "Female"


def raw_column_names() -> list[str]:
    """return raw CSV column names with the survey weight and task label"""
    cols = list(ATTRIBUTE_NAMES)
    cols.insert(_WEIGHT_POSITION, INSTANCE_WEIGHT_COLUMN)
    return cols + [TARGET_COLUMN]


# dataset and partition containers

@dataclass
class FeatureMeta:
    """feature layout and dataset counts used by downstream components"""

    feature_names: tuple[str, ...]
    in_features: int
    n_records: int
    n_raw_records: int
    n_duplicates_dropped: int
    positive_rate: float
    property_rate: float

    def to_json(self) -> dict:
        return {
            "in_features": self.in_features,
            "n_records": self.n_records,
            "n_raw_records": self.n_raw_records,
            "n_duplicates_dropped": self.n_duplicates_dropped,
            "positive_rate": round(self.positive_rate, 6),
            "property_rate": round(self.property_rate, 6),
        }


@dataclass
class CensusData:
    """Hold an encoded dataset with features, task labels, and property indicators

    Loaders store X as float32 and y and prop as int8
    CelebA reuses this container with flattened image features
    """

    X: np.ndarray
    y: np.ndarray
    prop: np.ndarray
    meta: FeatureMeta

    def __len__(self) -> int:
        return int(self.X.shape[0])


@dataclass
class DataSplits:
    """disjoint row-index pools drawn before client partitioning"""

    client_pool: np.ndarray
    auxiliary_pool: np.ndarray
    task_validation: np.ndarray
    held_out_test: np.ndarray
    seed: int

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "client_pool": self.client_pool,
            "auxiliary_pool": self.auxiliary_pool,
            "task_validation": self.task_validation,
            "held_out_test": self.held_out_test,
        }


@dataclass
class ClientPartition:
    """client rows with realized rates and the attack's evaluation label"""

    client_id: int
    indices: list[int]
    property_prevalence: float          # share of property-positive records
    property_label: int                 # high/low class, or a task-rate pseudo-label in label_matched mode
    label_positive_rate: float = 0.0    # task-positive share
    target_positive_rate: float = 0.0   # requested task-positive share 


@dataclass
class PartitionReport:
    """client partitions and their largest property and task-rate deviations"""

    partitions: list[ClientPartition] = field(default_factory=list)
    max_prevalence_deviation: float = 0.0
    max_label_deviation: float = 0.0


# loading and encoding

def load_celeba(cfg: DataConfig) -> CensusData:
    """Load cached CelebA features with Smiling labels and female indicators

    The cache provides X, y, and prop arrays
    X uses flattened image rows shaped (n, 3 * image_width * image_height)
    prop follows the female-positive convention used for Census

    Known cache filenames have separate expected image counts
    Other filenames use EXPECTED_CELEBA_IMAGES as the expected count
    Raise FileNotFoundError for a missing cache or ValueError for a count mismatch
    """
    path = Path(cfg.data_root) / "celeba" / cfg.celeba_cache
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the CelebA preparation step first."
        )
    with np.load(path) as d:
        X, y, prop = d["X"].astype(np.float32), d["y"].astype(np.int8), d["prop"].astype(np.int8)

    expected = KNOWN_CELEBA_CACHES.get(path.name, EXPECTED_CELEBA_IMAGES)
    if X.shape[0] != expected:
        raise ValueError(
            f"expected {expected:,} CelebA images in {path.name}, got "
            f"{X.shape[0]:,} (at {path}). This is a different or incomplete "
            "cache — refusing to continue, for the same reason the Census loader "
            "refuses a wrong record count. Known caches: "
            f"{KNOWN_CELEBA_CACHES}."
        )

    meta = FeatureMeta(
        feature_names=tuple(f"px{i}" for i in range(X.shape[1])),
        in_features=int(X.shape[1]), n_records=int(X.shape[0]),
        n_raw_records=int(X.shape[0]), n_duplicates_dropped=0,
        positive_rate=float(y.mean()), property_rate=float(prop.mean()),
    )
    return CensusData(X=X, y=y, prop=prop, meta=meta)


def load_dataset(cfg: DataConfig) -> CensusData:
    """Load and encode Census-KDD, or dispatch to load_celeba for CelebA

    Census loading combines the raw data and test files and checks their total
    against EXPECTED_RECORDS before cleaning
    Remove the survey weight and extract task and property labels before encoding
    When enabled, deduplication keeps the first row with each feature combination
    The task label is already excluded from that comparison

    Continuous scaling and categorical encoding use the full loaded feature
    table before make_splits creates the four pools
    Return encoded features with aligned labels and metadata
    Raise FileNotFoundError for missing files or ValueError for a raw count mismatch
    """
    if cfg.dataset == "celeba":
        return load_celeba(cfg)

    root = Path(cfg.data_root) / "census_kdd"
    data_file, test_file = root / "census-income.data", root / "census-income.test"
    for f in (data_file, test_file):
        if not f.exists():
            raise FileNotFoundError(
                f"{f} not found. Census-KDD (UCI 117) must be downloaded to "
                f"{root} before running. See CLAUDE.md."
            )

    names = raw_column_names()
    frames = [
        pd.read_csv(f, header=None, names=names, skipinitialspace=True,
                    na_values=[], keep_default_na=False)
        for f in (data_file, test_file)
    ]
    df = pd.concat(frames, ignore_index=True)

    n_raw = len(df)
    if n_raw != EXPECTED_RECORDS:
        raise ValueError(
            f"expected {EXPECTED_RECORDS} Census-KDD records, got {n_raw}. "
            "This is probably a different census dataset — refusing to continue."
        )

    # exclude the survey sampling weight from model features
    df = df.drop(columns=[INSTANCE_WEIGHT_COLUMN])

    # retain task and property labels separately from encoded inputs
    y = df[TARGET_COLUMN].str.strip().str.startswith("50000+").to_numpy(np.int8)
    prop = (df[PROPERTY_COLUMN].str.strip() == PROPERTY_POSITIVE_VALUE).to_numpy(np.int8)
    df = df.drop(columns=[TARGET_COLUMN])

    # deduplicate on feature content so repeated inputs are less likely
    # to appear in both client and auxiliary pools
    n_dropped = 0
    if cfg.drop_duplicates:
        keep = ~df.duplicated(keep="first").to_numpy()
        n_dropped = int((~keep).sum())
        df, y, prop = df.loc[keep].reset_index(drop=True), y[keep], prop[keep]

    # remove sex inputs after deduplication so this ablation does not
    # merge rows that differ only in sex and change the later splits
    if getattr(cfg, "drop_sex_inputs", False):
        df = df.drop(columns=[PROPERTY_COLUMN])

    X, feature_names = _encode(df, cfg)

    meta = FeatureMeta(
        feature_names=tuple(feature_names),
        in_features=X.shape[1],
        n_records=X.shape[0],
        n_raw_records=n_raw,
        n_duplicates_dropped=n_dropped,
        positive_rate=float(y.mean()),
        property_rate=float(prop.mean()),
    )
    return CensusData(X=X, y=y, prop=prop, meta=meta)


def _encode(df: pd.DataFrame, cfg: DataConfig) -> tuple[np.ndarray, list[str]]:
    """Standardize continuous columns and one-hot encode the remaining columns

    Fit means, standard deviations, and categories on the supplied frame
    Constant continuous columns use a standard deviation of one
    Literal "?" values remain categorical levels rather than being imputed
    If min_category_count is positive, combine rarer levels into "__other__"

    Return a dense float32 matrix and feature names in matching column order
    """
    continuous = [c for c in df.columns if c in CONTINUOUS_ATTRIBUTES]
    nominal = [c for c in df.columns if c not in CONTINUOUS_ATTRIBUTES]

    blocks: list[np.ndarray] = []
    names: list[str] = []

    if continuous:
        cont = df[continuous].to_numpy(np.float64)
        mean, std = cont.mean(0), cont.std(0)
        std[std == 0] = 1.0
        blocks.append(((cont - mean) / std).astype(np.float32))
        names.extend(continuous)

    for col in nominal:
        values = df[col].astype(str).str.strip()
        if cfg.min_category_count > 0:
            counts = values.value_counts()
            rare = set(counts[counts < cfg.min_category_count].index)
            if rare:
                values = values.where(~values.isin(rare), "__other__")
        dummies = pd.get_dummies(values, prefix=col, prefix_sep="=")
        blocks.append(dummies.to_numpy(np.float32))
        names.extend(dummies.columns.tolist())

    return np.hstack(blocks), names


# data-pool splitting

def make_splits(data: CensusData, cfg: DataConfig, seed: int) -> DataSplits:
    """Assign every row to one of four disjoint pools using the supplied seed

    The default path splits each binary (property, task-label) cell separately
    to keep their proportions similar across pools, subject to integer rounding
    With identity_grouped_split enabled, assign whole identities instead

    Return sorted indices for each pool
    Raise ValueError if the configured fractions do not sum to one
    """
    fracs = {
        "client_pool": cfg.client_pool_frac,
        "auxiliary_pool": cfg.auxiliary_pool_frac,
        "task_validation": cfg.task_val_frac,
        "held_out_test": cfg.held_out_test_frac,
    }
    total = sum(fracs.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1.0, got {total:.6f} ({fracs})")

    rng = np.random.default_rng(_derive_seed(seed, "splits"))

    # optionally keep whole identities together instead of splitting rows
    # see tests/test_identity_grouped_split.py
    if getattr(cfg, "identity_grouped_split", False):
        return _identity_grouped_splits(data, cfg, seed, fracs, rng)

    out: dict[str, list[np.ndarray]] = {k: [] for k in fracs}

    # split within each property and task-label cell to preserve their mix
    for p in (0, 1):
        for lab in (0, 1):
            cell = np.flatnonzero((data.prop == p) & (data.y == lab))
            rng.shuffle(cell)
            edges = np.cumsum([fracs[k] for k in fracs][:-1]) * len(cell)
            for name, part in zip(fracs, np.split(cell, edges.astype(int))):
                out[name].append(part)

    merged = {k: np.sort(np.concatenate(v)) for k, v in out.items()}
    return DataSplits(seed=seed, **merged)


def _identity_grouped_splits(data, cfg: DataConfig, seed: int, fracs, rng) -> "DataSplits":
    """Assign whole identities to pools so one person cannot span multiple pools

    Group identities by their majority property value, with ties assigned to one
    Task labels can vary within an identity, so they are not stratification keys
    Mixed property annotations may also cause realized prevalence to drift

    Within each majority group, shuffle ties and assign larger identities first
    Choose the pool with the smallest filled-to-target ratio
    Fractions specify target row counts rather than exact sizes because an
    identity's rows remain together
    """
    from .celeba_identity import identities_for   # load identity metadata associated with the cached rows

    cid = identities_for(data)
    uniq = np.unique(cid)
    # use the majority property annotation when an identity has mixed labels
    maj = {}
    order = np.argsort(cid, kind="stable")
    c_sorted = cid[order]
    p_sorted = np.asarray(data.prop)[order]
    bounds = np.flatnonzero(np.diff(c_sorted)) + 1
    for ident, block in zip(uniq, np.split(p_sorted, bounds)):
        maj[int(ident)] = int(block.mean() >= 0.5)

    names = list(fracs)
    targets = {n: fracs[n] * len(cid) for n in names}
    assigned = {n: [] for n in names}
    filled = {n: 0 for n in names}

    counts = {int(i): int((cid == i).sum()) for i in uniq}
    for sex in (0, 1):                       # process majority-property groups separately
        group = [i for i in map(int, uniq) if maj[i] == sex]
        rng.shuffle(group)
        # place larger identities first to limit overshoot near pool targets
        group.sort(key=lambda i: -counts[i])
        for ident in group:
            # choose the pool furthest below its target in relative terms
            pool = min(names, key=lambda n: filled[n] / targets[n] if targets[n] else 1.0)
            assigned[pool].append(ident)
            filled[pool] += counts[ident]

    idx = {n: np.sort(np.flatnonzero(np.isin(cid, assigned[n]))) for n in names}
    return DataSplits(client_pool=idx["client_pool"],
                      auxiliary_pool=idx["auxiliary_pool"],
                      task_validation=idx["task_validation"],
                      held_out_test=idx["held_out_test"], seed=seed)


def _derive_seed(seed: int, purpose: str) -> int:
    """derive a reproducible purpose-specific random seed from the run seed"""
    h = hashlib.sha256(f"{seed}:{purpose}".encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**63)


# client partitioning

#: reject absolute prevalence deviations above two percentage points
PREVALENCE_TOLERANCE = 0.02


def partition_clients(
    data: CensusData,
    pool: np.ndarray,
    cfg: DataConfig,
    fl: FLConfig,
    seed: int,
    report: bool = False,
    fixed_client_size: int | None = None,
) -> list[ClientPartition] | PartitionReport:
    """Build disjoint, equally sized clients with controlled property prevalence

    Assign high and low property groups, giving the extra client to high when
    the client count is odd
    Shuffle group assignments and fill order so later shortages are not tied
    systematically to one property group

    Property counts take priority over requested task-label proportions
    Fill each property quota from its positive and negative task-label cells,
    backfilling within the same property when a task-label cell is exhausted
    Dirichlet shares set task-rate targets in the default mode
    The decorrelated mode targets the pool task-positive rate within both
    property groups instead

    The label_matched control gives all clients the same target prevalence,
    then assigns evaluation labels by ranking realized task-positive rates

    If fixed_client_size is supplied, use that size or reject infeasible property
    quotas rather than silently shrinking clients
    Otherwise derive a shared size from available rows and rounded quotas

    Return partitions, or a PartitionReport when report is true
    Raise ValueError for a nonpositive client count or infeasible size
    Raise RuntimeError for unequal realized sizes or excessive prevalence drift
    """
    if fl.num_clients <= 0:
        raise ValueError("num_clients must be positive")

    rng = np.random.default_rng(_derive_seed(seed, "partition"))
    pool = np.asarray(pool)

    # balance high and low groups, assigning an odd extra client to high
    # shuffle labels and fill order so resource shortages late in filling
    # are not systematically associated with one property class
    n_high = (fl.num_clients + 1) // 2
    property_labels = np.array([1] * n_high + [0] * (fl.num_clients - n_high))
    rng.shuffle(property_labels)

    if cfg.partition_mode == "label_matched":
        # hold sex share constant while allowing task-rate variation
        # task-rate pseudo-labels assigned below test for a label-distribution shortcut
        matched = cfg.matched_prevalence
        if matched is None:
            matched = (cfg.prevalence_high + cfg.prevalence_low) / 2.0
        prevalences = np.full(fl.num_clients, float(matched))
    else:
        prevalences = np.where(property_labels == 1, cfg.prevalence_high, cfg.prevalence_low)

    fill_order = rng.permutation(fl.num_clients)

    # size clients using the limiting property group so neither female
    # nor male demand exceeds the available rows
    n_female_avail = int((data.prop[pool] == 1).sum())
    n_male_avail = len(pool) - n_female_avail
    demand_female = float(prevalences.sum())               # female demand per unit of shared client size
    demand_male = float(fl.num_clients - demand_female)

    def integer_demand(n: int) -> tuple[int, int]:
        """Count required property-positive and property-negative rows at size n

        Use the rounded quota for each client, since summing fractional demands
        can underestimate the total by a few rows
        """
        per_f = [int(round(p * n)) for p in prevalences]
        return sum(per_f), sum(n - f for f in per_f)

    if fixed_client_size is not None:
        # preserve the caller's fixed size or fail, since silently shrinking
        # some clients could make size a cue for the property label
        n_per_client = int(fixed_client_size)
        need_f, need_m = integer_demand(n_per_client)
        if need_f > n_female_avail or need_m > n_male_avail:
            raise ValueError(
                f"cannot give {fl.num_clients} clients {n_per_client} rows each at "
                f"prevalences {cfg.prevalence_low}/{cfg.prevalence_high}: need "
                f"{need_f} female / {need_m} male, pool has "
                f"{n_female_avail} / {n_male_avail}"
            )
    elif cfg.partition_mode == "decorrelated":
        # matching the pool task rate inside both property groups draws on
        # all four cells, so the rarest required cell can limit client size
        q = float(data.y[pool].mean())
        cell_demand = {
            (1, 1): demand_female * q, (1, 0): demand_female * (1.0 - q),
            (0, 1): demand_male * q,   (0, 0): demand_male * (1.0 - q),
        }
        n_per_client = len(pool) // fl.num_clients
        for (p, lab), dem in cell_demand.items():
            if dem > 0:
                avail = int(((data.prop[pool] == p) & (data.y[pool] == lab)).sum())
                n_per_client = min(n_per_client, int(avail // dem))
    else:
        n_per_client = len(pool) // fl.num_clients
        if demand_female > 0:
            n_per_client = min(n_per_client, int(n_female_avail // demand_female))
        if demand_male > 0:
            n_per_client = min(n_per_client, int(n_male_avail // demand_male))

    if fixed_client_size is None:
        # rounded per-client quotas may exceed the fractional size bound
        # reduce the shared size until both property totals fit
        while n_per_client > 0:
            need_f, need_m = integer_demand(n_per_client)
            if need_f <= n_female_avail and need_m <= n_male_avail:
                break
            n_per_client -= 1

    if n_per_client == 0:
        raise ValueError(
            f"pool of {len(pool)} rows ({n_female_avail} female / {n_male_avail} male) "
            f"cannot supply {fl.num_clients} clients at prevalences "
            f"{cfg.prevalence_low}/{cfg.prevalence_high}"
        )

    # smaller alpha concentrates positive-label shares on fewer clients
    # larger alpha makes the requested shares more uniform
    shares = rng.dirichlet(np.full(fl.num_clients, cfg.dirichlet_alpha))

    # shuffled cells allow disjoint draws with same-property backfilling
    cells: dict[tuple[int, int], list[int]] = {}
    for p in (0, 1):
        for lab in (0, 1):
            idx = pool[(data.prop[pool] == p) & (data.y[pool] == lab)]
            idx = idx.copy()
            rng.shuffle(idx)
            cells[(p, lab)] = list(idx)

    n_pos_pool = len(cells[(0, 1)]) + len(cells[(1, 1)])

    # when pool positives exceed total client capacity, scale shares by
    # the pool positive rate instead of allocating the entire positive pool
    # this avoids oversized quotas when clients use only a small part of the pool
    # retain the original quota formula outside that condition
    pool_pos_rate = (n_pos_pool / len(pool)) if len(pool) else 0.0
    quota_overflows = n_pos_pool > fl.num_clients * n_per_client

    by_cid: dict[int, ClientPartition] = {}
    max_prev_dev = 0.0
    max_label_dev = 0.0

    for cid in fill_order:
        cid = int(cid)
        prevalence = float(prevalences[cid])
        n_female = int(round(prevalence * n_per_client))
        n_male = n_per_client - n_female

        # set the requested task rate before enforcing available cell counts
        if cfg.partition_mode == "decorrelated":
            # use one task-rate target across clients and within both property groups
            # this control removes Dirichlet task-rate variation
            target_pos = float(data.y[pool].mean())
        else:
            if quota_overflows:
                target_pos = min(1.0, shares[cid] * fl.num_clients * pool_pos_rate)
            else:
                target_pos = min(1.0, shares[cid] * n_pos_pool / n_per_client)

        taken: list[int] = []
        for p, quota in ((1, n_female), (0, n_male)):
            want_pos = int(round(target_pos * quota))
            got_pos = _take(cells[(p, 1)], want_pos)
            # preserve the property quota by backfilling within the same sex group
            got_neg = _take(cells[(p, 0)], quota - len(got_pos))
            if len(got_pos) + len(got_neg) < quota:
                got_pos += _take(cells[(p, 1)], quota - len(got_pos) - len(got_neg))
            taken.extend(got_pos + got_neg)

        taken_arr = np.array(sorted(taken), dtype=np.int64)
        realized_prev = float(data.prop[taken_arr].mean()) if len(taken_arr) else 0.0
        realized_pos = float(data.y[taken_arr].mean()) if len(taken_arr) else 0.0

        max_prev_dev = max(max_prev_dev, abs(realized_prev - prevalence))
        max_label_dev = max(max_label_dev, abs(realized_pos - target_pos))

        by_cid[cid] = ClientPartition(
            client_id=cid,
            indices=taken_arr.tolist(),
            property_prevalence=realized_prev,
            property_label=int(property_labels[cid]),
            label_positive_rate=realized_pos,
            target_positive_rate=float(target_pos),
        )

    partitions = [by_cid[cid] for cid in range(fl.num_clients)]

    if cfg.partition_mode == "label_matched":
        # rank by realized task rate to create pseudo-labels for the confound control
        # ties retain the original client order
        order = sorted(partitions, key=lambda p: p.label_positive_rate, reverse=True)
        n_pseudo_high = (fl.num_clients + 1) // 2
        for rank, part in enumerate(order):
            part.property_label = 1 if rank < n_pseudo_high else 0

    # equal sizes prevent sample count from becoming a shortcut for
    # distinguishing high- and low-prevalence clients
    sizes = {len(p.indices) for p in partitions}
    if len(sizes) > 1:
        raise RuntimeError(
            f"clients differ in size {sorted(sizes)}: size would leak the property "
            "label. Every client must hold the same number of rows regardless of "
            "its prevalence."
        )

    if max_prev_dev > PREVALENCE_TOLERANCE:
        raise RuntimeError(
            f"realized property prevalence drifted by {max_prev_dev:.4f} "
            f"(tolerance {PREVALENCE_TOLERANCE}). The property margin is the "
            "attack's ground-truth label and must not drift — the pool is "
            "probably too small or too skewed for these prevalences."
        )

    if report:
        return PartitionReport(partitions, max_prev_dev, max_label_dev)
    return partitions


def _take(bucket: list[int], n: int) -> list[int]:
    """remove and return up to n indices from the front of a shuffled bucket"""
    n = max(0, min(n, len(bucket)))
    out = bucket[:n]
    del bucket[:n]
    return out


def _feasible_draw_size(data, pool, cfg: DataConfig, want: int,
                        client_size: int) -> int:
    """Estimate a balanced shadow-cohort size from the available property groups

    Prefer the target federation's client count so Dirichlet task-label shares
    come from a comparable cohort
    Reduce the estimate using average high/low property demand and prefer an
    even count for balanced groups

    The estimate is floored at two before being capped at want
    It is not a feasibility guarantee for very small pools or rounded quotas
    partition_clients checks the requested fixed size when drawing the cohort
    """
    pool = np.asarray(pool)
    have_prop = int((data.prop[pool] == 1).sum())
    have_other = int(len(pool) - have_prop)
    mean_prev = (cfg.prevalence_high + cfg.prevalence_low) / 2
    per_client_prop = client_size * mean_prev
    per_client_other = client_size * (1 - mean_prev)
    k = min(want,
            int(have_prop // per_client_prop) if per_client_prop else want,
            int(have_other // per_client_other) if per_client_other else want)
    k = max(2, k - (k % 2))          # prefer even cohorts for balanced high/low groups
    return min(k, want)


def make_shadow_partitions(
    data: CensusData,
    auxiliary_pool: np.ndarray,
    cfg: DataConfig,
    fl: FLConfig,
    num_shadow: int,
    seed: int,
    client_size: int,
) -> list[ClientPartition]:
    """Draw labelled shadow clients from the auxiliary pool

    client_size is required and should match the real clients' size
    Every draw uses that fixed size so sample count does not encode the
    shadow's high or low property label

    Alternate high and low shadows using a separate derived seed for each draw
    With shadow_label_matched enabled, draw a balanced multi-client cohort and
    retain one client of the requested property class
    Otherwise draw a single client at the requested prevalence
    cfg.shadow_mode selects the partitioning mode independently of the targets

    Different shadow draws may reuse auxiliary rows
    They remain row-disjoint from real clients when their source pools are disjoint
    """
    auxiliary_pool = np.asarray(auxiliary_pool)

    shadows: list[ClientPartition] = []
    for i in range(num_shadow):
        # restart from the auxiliary pool for each separately seeded draw
        single = FLConfig(**{**fl.__dict__, "num_clients": 1})
        high = i % 2 == 0
        sub = DataConfig(**{**cfg.__dict__})
        if cfg.shadow_label_matched:
            # retain both prevalence groups in multi-client draws so the cohort
            # has property demand closer to the real federation
            sub.prevalence_high = cfg.prevalence_high
            sub.prevalence_low = cfg.prevalence_low
        else:
            sub.prevalence_high = cfg.prevalence_high if high else cfg.prevalence_low
            sub.prevalence_low = sub.prevalence_high
        # use the configured shadow mode rather than inheriting the target control
        # this lets label_matched targets be evaluated with property-labelled shadows
        sub.partition_mode = cfg.shadow_mode

        # a multi-client cohort gives each retained shadow a Dirichlet share
        # shaped by cohort size and competition for available label cells
        # a single-client Dirichlet share would always equal one
        draw_fl = single
        if cfg.shadow_label_matched:
            draw_fl = FLConfig(**{**fl.__dict__,
                                  "num_clients": _feasible_draw_size(
                                      data, auxiliary_pool, sub, fl.num_clients,
                                      client_size)})
        drawn = partition_clients(
            data, auxiliary_pool, sub, draw_fl,
            _derive_seed(seed, f"shadowpart{i}"), fixed_client_size=client_size)
        if cfg.shadow_label_matched:
            side = [p for p in drawn if p.property_label == (1 if high else 0)]
            part = side[(i // 2) % len(side)]
        else:
            part = drawn[0]
        part.client_id = i
        part.property_label = 1 if high else 0
        shadows.append(part)
    return shadows


# split and partition manifests

def split_artifact(data: CensusData, splits: DataSplits, cfg: DataConfig) -> dict:
    """Describe a split with configuration fields, metadata, and index fingerprints

    Store row counts and the first 16 hexadecimal digits of each SHA-256 digest
    instead of embedding all index arrays
    Regeneration can compare these fingerprints to check the split

    The dataset name and expected raw count are fixed to Census-KDD here
    This manifest records selected configuration fields rather than every setting
    """
    return {
        "dataset": "census_kdd",
        "expected_records": EXPECTED_RECORDS,
        "seed": splits.seed,
        "config": {
            "drop_duplicates": cfg.drop_duplicates,
            "min_category_count": cfg.min_category_count,
            "client_pool_frac": cfg.client_pool_frac,
            "auxiliary_pool_frac": cfg.auxiliary_pool_frac,
            "task_val_frac": cfg.task_val_frac,
            "held_out_test_frac": cfg.held_out_test_frac,
        },
        "meta": data.meta.to_json(),
        "splits": {
            name: {"n": int(idx.size), "sha256": _checksum(idx)}
            for name, idx in splits.as_dict().items()
        },
    }


def partition_artifact(partitions: list[ClientPartition]) -> dict:
    """Describe each client's size, labels, rates, and row-index fingerprint
    """
    return {
        "num_clients": len(partitions),
        "clients": [
            {
                "client_id": p.client_id,
                "n": len(p.indices),
                "property_label": p.property_label,
                "property_prevalence": round(p.property_prevalence, 6),
                "label_positive_rate": round(p.label_positive_rate, 6),
                "target_positive_rate": round(p.target_positive_rate, 6),
                "sha256": _checksum(np.asarray(p.indices, dtype=np.int64)),
            }
            for p in partitions
        ],
    }


def _checksum(idx: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()[:16]


def write_artifact(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    return path

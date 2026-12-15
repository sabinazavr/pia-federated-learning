"""settings for datasets, federations, attacks, mitigations, and evaluation
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Literal, Optional, Union, get_args, get_origin, get_type_hints

import yaml

# configuration choices

# use a distinct key for Census-Income (KDD), UCI 117, to avoid
# confusing it with the smaller Adult dataset
Dataset = Literal["census_kdd", "celeba"]

# passive attacker roles distinguished by access to client updates
Role = Literal[
    "server_per_client",   # server sees individual client updates
    "server_aggregate",    # server sees only aggregated updates
    "client",              # one participating client
    "colluding_clients",   # coalition of participating clients
    "server_client",       # server and one cooperating client
]

# property: vary property prevalence across high and low clients
# label_matched: hold prevalence constant and label clients by task-positive rate
# decorrelated: target the same task-positive rate within each property group
# decorrelated mode ignores dirichlet_alpha and may require smaller clients
PartitionMode = Literal["property", "label_matched", "decorrelated"]

#: keep shadow partitioning separate so label_matched targets can be
#: evaluated using an attack trained on property-labelled shadows
ShadowMode = Literal["property", "decorrelated"]

Mitigation = Literal[
    "none",
    "dp_sgd",              # apply DP-SGD during local training
    "compression",         # keep update coordinates with the largest magnitudes
    "aggregate_only",      # model aggregate-only access
    "dropout",             # dropout regularization
    "selective_sharing",   # select layers using measured leakage
    "fixed_withholding",   # withhold tensor names chosen in advance
    "random_mask",         # withhold randomly selected coordinates across the full update
]


@dataclass
class DataConfig:
    dataset: Dataset = "census_kdd"
    # task and property names, with Census defaults for income and female share
    task: str = "income"
    property: str = "sex"
    # target property proportions for high and low clients
    prevalence_high: float = 0.8
    prevalence_low: float = 0.2
    # control variation in task-label proportions across clients
    dirichlet_alpha: float = 0.5
    data_root: str = "./data"

    # label_matched uses one prevalence for all clients and task-rate pseudo-labels
    # use the midpoint of prevalence_high and prevalence_low when set to None
    partition_mode: PartitionMode = "property"
    matched_prevalence: Optional[float] = None
    # draw each shadow within a multi-client cohort, then retain one client
    # this avoids the one-client Dirichlet share always being one
    # keep the default off to preserve earlier experiment settings
    shadow_label_matched: bool = False
    # choose the prepared image cache explicitly to reproduce runs on either version
    celeba_cache: str = "celeba_32.npz"
    # keep each CelebA person's images in one data pool instead of splitting rows
    identity_grouped_split: bool = False
    # remove sex inputs after deduplication while retaining the property labels
    # see s2_sex_columns_removed.md and decision D78
    drop_sex_inputs: bool = False
    # use decorrelated shadows for that experiment family, including
    # its label_matched target control
    shadow_mode: ShadowMode = "property"
    # fix rows per client for size-matched comparisons
    # the partitioner raises if the requested size cannot fit
    fixed_client_size: Optional[int] = None

    # split rows before client partitioning
    # client_pool supplies real clients, auxiliary_pool supplies shadows
    # task_validation supports tuning, held_out_test supports final utility evaluation
    # changing these fractions changes the data underlying the results
    client_pool_frac: float = 0.45
    auxiliary_pool_frac: float = 0.35
    task_val_frac: float = 0.10
    held_out_test_frac: float = 0.10

    # remove repeated feature rows before splitting to keep identical
    # input content from appearing in both client and auxiliary pools
    drop_duplicates: bool = True
    # combine categories below this count into "__other__" before one-hot encoding
    # zero keeps every category
    min_category_count: int = 0


@dataclass
class FLConfig:
    num_clients: int = 10
    participation_rate: float = 1.0
    num_rounds: int = 50
    local_epochs: int = 1
    batch_size: int = 64
    algorithm: Literal["fedavg", "fedsgd"] = "fedavg"
    # checkpoints used to evaluate the attack within a run
    attack_eval_rounds: tuple[int, ...] = (1, 5, 10, 25, 50)
    # also capture updates between checkpoints for partially participating clients
    # evaluation uses the latest captured update at or before each checkpoint
    capture_all_rounds: bool = False


@dataclass
class AttackConfig:
    role: Role = "server_per_client"
    coalition_size: int = 1          # number of cooperating clients for colluding_clients
    num_shadow_clients: int = 200     # labelled shadow instances for attack training
    # retain logistic regression as the primary model across comparisons
    # the attack runner also fits an MLP to check sensitivity to model choice
    attack_model: Literal["mlp", "logreg", "gbdt", "rf", "deepsets"] = "logreg"
    # optional Melis-style preprocessing: abs -> L2 normalization -> standardization
    abs_features: bool = False
    l2_normalize: bool = False


@dataclass
class MitigationConfig:
    kind: Mitigation = "none"
    # local-training privacy settings
    dp_epsilon: Optional[float] = None
    dp_max_grad_norm: float = 1.0
    # update sparsification
    compression_ratio: Optional[float] = None      # fraction zeroed, so 0.99 retains the top 1%
    # training regularization
    dropout_p: Optional[float] = None
    l2_lambda: Optional[float] = None
    # leakage-ranked layer selection
    num_layers_withheld: Optional[int] = None       # number of highest-leakage layers to withhold
    selective_mode: Literal["withhold", "freeze"] = "withhold"
    # fixed tensor names, chosen without ranking measured leakage
    withhold_layers: tuple = ()
    # for a count-matched control, use the same coordinate count as fixed withholding
    # draw positions across the whole update to avoid selecting that same tensor
    mask_coordinates: Optional[int] = None
    mask_seed: Optional[int] = None


@dataclass
class EvalConfig:
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    results_dir: str = "./results"


# load YAML overrides


def _unwrap_optional(tp):
    """unwrap typing.Optional[X] to X, leaving other types unchanged"""
    if get_origin(tp) is Union:
        args = [a for a in get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _coerce(value, tp, where: str):
    """convert YAML lists to typed tuples and check supported field types"""
    tp = _unwrap_optional(tp)

    if value is None:
        return None

    if get_origin(tp) is Literal:
        allowed = get_args(tp)
        if value not in allowed:
            raise ValueError(
                f"{where}: {value!r} is not a valid choice. Expected one of {list(allowed)}"
            )
        return value

    # convert YAML sequences to tuples for parameterized tuple fields
    if get_origin(tp) is tuple:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{where}: expected a list, got {type(value).__name__}")
        (elem_tp,) = {a for a in get_args(tp) if a is not Ellipsis} or {int}
        return tuple(_coerce(v, elem_tp, where) for v in value)

    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)

    if tp in (int, float, str, bool) and not isinstance(value, tp):
        raise TypeError(f"{where}: expected {tp.__name__}, got {type(value).__name__} ({value!r})")

    return value


def _build_section(cls, raw: dict, section: str):
    """apply section overrides to dataclass defaults, rejecting unknown keys"""
    if not isinstance(raw, dict):
        raise TypeError(f"section '{section}': expected a mapping, got {type(raw).__name__}")

    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}

    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"section '{section}': unknown key(s) {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}. Extend the schema in config.py "
            "rather than adding free-form keys."
        )

    kwargs = {
        key: _coerce(value, hints[key], f"{section}.{key}")
        for key, value in raw.items()
    }
    return cls(**kwargs)


@dataclass
class RunConfig:
    name: str = "reference"
    data: DataConfig = field(default_factory=DataConfig)
    fl: FLConfig = field(default_factory=FLConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    mitigation: MitigationConfig = field(default_factory=MitigationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @staticmethod
    def from_yaml(path: str) -> "RunConfig":
        """Load YAML settings, keeping defaults for fields not supplied

        Reject unknown keys, invalid Literal choices, and unsupported value types
        Convert YAML lists to tuples for parameterized tuple fields
        """
        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        if not isinstance(raw, dict):
            raise TypeError(f"{path}: top level must be a mapping, got {type(raw).__name__}")

        raw = dict(raw)
        sections = {
            "data": DataConfig,
            "fl": FLConfig,
            "attack": AttackConfig,
            "mitigation": MitigationConfig,
            "eval": EvalConfig,
        }

        kwargs: dict = {}
        for key, cls in sections.items():
            kwargs[key] = _build_section(cls, raw.pop(key, None) or {}, key)

        if "name" in raw:
            kwargs["name"] = str(raw.pop("name"))

        if raw:
            raise ValueError(
                f"{path}: unknown top-level key(s) {sorted(raw)}. "
                f"Valid keys: ['name', {', '.join(repr(s) for s in sections)}]"
            )

        return RunConfig(**kwargs)

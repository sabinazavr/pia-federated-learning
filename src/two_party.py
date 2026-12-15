"""Two-client federation

The target draws from the client pool and the adversary draws from the
auxiliary pool used for shadow data
Use a fixed pool split and adversary draw to keep the adversary's data
constant while varying the target across federation seeds
Exclude the adversary's rows from the pool used to draw shadow targets

With two equally weighted clients, subtracting the adversary's contribution
from the global update recovers the target update

Each federation contributes one target, so pooled class balance depends on
the seed schedule rather than on the two participating clients
"""

from __future__ import annotations

import numpy as np

from .capture import flatten_update
from .config import DataConfig, FLConfig
from .data import ClientPartition, partition_clients

# keep the pool split fixed so the adversary's source pool does not
# change across federation seeds
SPLIT_SEED = 0

# keep the adversary draw independent of the target seed
ADVERSARY_SEED = 20260813

# fixed adversary property prevalence, independent of the configured
# high and low target prevalences
ADVERSARY_PREVALENCE = 0.5


def adversary_shard(data, auxiliary_pool, cfg: DataConfig, fl: FLConfig,
                    client_size: int) -> ClientPartition:
    """Build the adversary's partition with a fixed seed and 0.5 property prevalence

    Use the shared client partitioner in property mode and assign client ID 0
    Set property_label to -1 to distinguish this partition from scored targets
    Callers must exclude it from target scoring

    Repeated calls select the same rows when the dataset, auxiliary pool,
    remaining partition settings, and client_size are unchanged
    The fixed seed alone does not keep the shard stable if those inputs change
    """
    sub = DataConfig(**{**cfg.__dict__})
    sub.prevalence_high = ADVERSARY_PREVALENCE
    sub.prevalence_low = ADVERSARY_PREVALENCE
    sub.partition_mode = "property"
    single = FLConfig(**{**fl.__dict__, "num_clients": 1})

    part = partition_clients(data, np.asarray(auxiliary_pool), sub, single,
                             ADVERSARY_SEED, fixed_client_size=client_size)[0]
    part.client_id = 0
    part.property_label = -1        # exclude this partition from target scoring
    return part


def target_label_for_seed(seed: int) -> int:
    """Return 1 for an even seed and 0 for an odd seed

    An equal count of even and odd seeds gives equal high- and low-prevalence
    target counts for pooled evaluation
    An arbitrary seed set is not necessarily balanced
    """
    return 1 - (seed % 2)


def target_shard(data, client_pool, cfg: DataConfig, fl: FLConfig, seed: int,
                 client_size: int, label: int | None = None) -> ClientPartition:
    """Draw two candidate clients and return the requested target as client ID 1

    Pass the configured prevalences and partition mode to the shared client
    partitioner with two clients and the requested fixed size
    Drawing a pair preserves the partitioner's allocation of rows between
    clients before one candidate is selected

    Use the seed's alternating label unless label is supplied explicitly
    Raise StopIteration if neither candidate has the requested property label
    """
    label = target_label_for_seed(seed) if label is None else label
    pair = FLConfig(**{**fl.__dict__, "num_clients": 2})
    parts = partition_clients(data, np.asarray(client_pool), cfg, pair, seed,
                              fixed_client_size=client_size)
    chosen = next(p for p in parts if p.property_label == label)
    chosen.client_id = 1
    return chosen


def two_party_partitions(data, splits, cfg: DataConfig, fl: FLConfig, seed: int,
                         client_size: int) -> list[ClientPartition]:
    """Return [adversary, target] with client IDs 0 and 1

    Use the same requested size for both partitions so sample-size-weighted
    FedAvg gives them equal weight
    The supplied auxiliary and client pools must be disjoint
    """
    return [adversary_shard(data, splits.auxiliary_pool, cfg, fl, client_size),
            target_shard(data, splits.client_pool, cfg, fl, seed, client_size)]


def remaining_auxiliary(auxiliary_pool, adversary: ClientPartition) -> np.ndarray:
    """Return sorted unique auxiliary indices excluding the adversary's rows

    Draw shadow targets from this pool to avoid sharing data with the fixed
    adversary, matching the separation between the real target and adversary
    """
    return np.setdiff1d(np.asarray(auxiliary_pool), np.asarray(adversary.indices))


def reconstruct_target_update(global_t, global_next, adversary_update,
                              num_clients: int = 2) -> np.ndarray:
    """Recover the peer's update from two equally weighted FedAvg contributions

    For K equally weighted participating clients,

        global_next - global_t = (1/K) * sum_i u_i

    Subtracting the adversary's known update gives, for K=2,

        u_target = 2 * (global_next - global_t) - u_adv

    For num_clients greater than two, the result is the sum of the other
    clients' updates rather than an individual target update
    The formula requires equal aggregation weights and a client count matching
    the contributions to this global transition

    Global parameters may be flat NumPy arrays or tensor sequences accepted by
    flatten_update
    adversary_update must already be flat and use the same coordinate order
    Return a NumPy array computed in float32

    Recovery is exact in real arithmetic, but float32 conversion, subtraction,
    and aggregation can introduce rounding error
    Callers comparing against a captured update must allow for that error
    This function does not validate client counts, weights, or input shapes
    """
    g_t = flatten_update(global_t) if not isinstance(global_t, np.ndarray) else global_t
    g_n = flatten_update(global_next) if not isinstance(global_next, np.ndarray) else global_next
    u_adv = np.asarray(adversary_update, dtype=np.float32)
    return (num_clients * (np.asarray(g_n, dtype=np.float32)
                           - np.asarray(g_t, dtype=np.float32)) - u_adv).astype(np.float32)

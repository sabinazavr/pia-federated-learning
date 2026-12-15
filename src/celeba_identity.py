"""Load CelebA identity metadata for identity-grouped data splits

Build the identity file with harnesses/celeba_identities.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SIDECAR = Path(__file__).resolve().parents[2] / "artifacts/celeba_identities.npz"


def identities_for(data) -> np.ndarray:
    """Load one identity ID per dataset row

    Check the row count and fingerprint of property and task labels
    Raise FileNotFoundError if the identity file is missing
    Raise ValueError if it does not match the dataset
    """
    if not SIDECAR.exists():
        raise FileNotFoundError(
            f"{SIDECAR} not found. Build it with `python -m harnesses.celeba_identities` "
            "-- the CelebA cache carries no celeb_id, so identity grouping needs it.")
    with np.load(SIDECAR, allow_pickle=False) as d:
        cid, meta = d["celeb_id"], json.loads(str(d["meta"][0]))
    if len(cid) != len(data.prop):
        raise ValueError(f"side-car has {len(cid)} rows, dataset has {len(data.prop)}")
    h = hashlib.sha256()
    h.update(np.asarray(data.prop, dtype=np.int8).tobytes())
    h.update(np.asarray(data.y, dtype=np.int8).tobytes())
    if h.hexdigest()[:16] != meta["cache_fingerprint"]:
        raise ValueError(
            "identity side-car does not match this dataset -- it was built against "
            f"cache {meta['cache_fingerprint']}. Rebuild rather than grouping on a "
            "stale mapping.")
    return cid

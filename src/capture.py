"""Store captured client updates and round-start global parameters for later analysis

Persisting observations lets attacks and feature comparisons reuse a
federation run instead of repeating training
Each client update is a flat float32 vector, with tensor names, sizes,
and shapes recorded in a shared manifest
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class LayerSpec:
    """Describe tensor names, sizes, and optional shapes in a flattened update

    All fields must follow the same tensor order
    """

    names: tuple[str, ...]
    sizes: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...] = ()

    @property
    def total(self) -> int:
        return sum(self.sizes)

    def slice_of(self, name: str) -> slice:
        """return the element-index slice for a named tensor, raising ValueError if absent"""
        i = self.names.index(name)
        start = sum(self.sizes[:i])
        return slice(start, start + self.sizes[i])

    def unflatten(self, flat: np.ndarray) -> dict[str, np.ndarray]:
        """Split a one-dimensional update into tensors keyed by name
        """
        if flat.size != self.total:
            raise ValueError(
                f"update has {flat.size} elements but the manifest describes {self.total}"
            )
        out: dict[str, np.ndarray] = {}
        for i, name in enumerate(self.names):
            chunk = flat[self.slice_of(name)]
            if self.shapes:
                chunk = chunk.reshape(self.shapes[i])
            out[name] = chunk
        return out

    def to_json(self) -> dict:
        return {
            "names": list(self.names),
            "sizes": list(self.sizes),
            "shapes": [list(s) for s in self.shapes],
        }

    @staticmethod
    def from_json(d: dict) -> "LayerSpec":
        return LayerSpec(
            tuple(d["names"]),
            tuple(int(s) for s in d["sizes"]),
            tuple(tuple(int(x) for x in s) for s in d.get("shapes", [])),
        )

    @staticmethod
    def from_arrays(names: Sequence[str], arrays: Sequence[np.ndarray]) -> "LayerSpec":
        arrs = [np.asarray(a) for a in arrays]
        return LayerSpec(
            tuple(names),
            tuple(int(a.size) for a in arrs),
            tuple(tuple(a.shape) for a in arrs),
        )


def flatten_update(arrays: Sequence[np.ndarray]) -> np.ndarray:
    """concatenate tensors in their supplied order as float32, returning an empty vector for no tensors"""
    if not arrays:
        return np.empty(0, dtype=np.float32)
    return np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in arrays])


class ObservationStore:
    """Read and write observations for one seed within a shared run directory

    scored_rounds is the capture filter, with None allowing every round
    for_run obtains this filter from attack_eval_rounds or capture_all_rounds
    """

    def __init__(
        self,
        root: str | Path,
        scored_rounds: Iterable[int] | None,
        seed: int = 0,
        compress: bool = True,
    ):
        self.root = Path(root)
        self.scored_rounds = None if scored_rounds is None else tuple(sorted(set(scored_rounds)))
        self.seed = seed
        self.compress = compress
        self.layers: LayerSpec | None = None

    # store construction

    @classmethod
    def for_run(cls, cfg, seed: int, compress: bool = True) -> "ObservationStore":
        """Build a store at results_dir / config_name / observations for the given seed

        Use the configured attack rounds unless capture_all_rounds is enabled
        """
        root = Path(cfg.eval.results_dir) / cfg.name / "observations"
        # capture all rounds when requested so checkpoint selection can use
        # earlier updates from clients that skipped a checkpoint round
        scored = None if getattr(cfg.fl, "capture_all_rounds", False) else cfg.fl.attack_eval_rounds
        return cls(root, scored, seed=seed, compress=compress)

    # archive paths

    @property
    def seed_dir(self) -> Path:
        return self.root / f"seed_{self.seed:02d}"

    def round_path(self, server_round: int) -> Path:
        return self.seed_dir / f"round_{server_round:04d}.npz"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    # writing observations

    def should_capture(self, server_round: int) -> bool:
        """return whether the round is allowed by the capture filter"""
        return self.scored_rounds is None or server_round in self.scored_rounds

    def record_round(
        self,
        server_round: int,
        per_client: Mapping[str | int, Sequence[np.ndarray]],
        layer_names: Sequence[str] | None = None,
    ) -> Path | None:
        """Write one archive mapping client keys to flattened float32 updates

        Return None when the round is excluded by the capture filter
        Otherwise return the archive path, replacing an existing file for that round
        """
        if not self.should_capture(server_round):
            return None

        self.seed_dir.mkdir(parents=True, exist_ok=True)

        flat = {str(cid): flatten_update(arrays) for cid, arrays in per_client.items()}

        if self.layers is None and per_client:
            first = next(iter(per_client.values()))
            names = layer_names if layer_names is not None else [f"param_{i}" for i in range(len(first))]
            self.layers = LayerSpec.from_arrays(names, first)
            self._write_manifest()

        path = self.round_path(server_round)
        save = np.savez_compressed if self.compress else np.savez
        save(path, **flat)
        return path

    def _write_manifest(self) -> None:
        """Write the shared manifest through a temporary file
        """
        import os
        import tempfile

        self.root.mkdir(parents=True, exist_ok=True)
        manifest = {
            "dtype": "float32",
            "compressed": self.compress,
            "scored_rounds": list(self.scored_rounds) if self.scored_rounds else None,
            "layers": self.layers.to_json() if self.layers else None,
        }
        fd, tmp = tempfile.mkstemp(dir=str(self.root), suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(manifest, f, indent=2)
            os.replace(tmp, self.manifest_path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # reading observations

    def load_manifest(self) -> dict:
        with open(self.manifest_path) as f:
            return json.load(f)

    def layer_spec(self) -> LayerSpec | None:
        if self.layers is None and self.manifest_path.exists():
            raw = self.load_manifest().get("layers")
            self.layers = LayerSpec.from_json(raw) if raw else None
        return self.layers

    def captured_rounds(self) -> list[int]:
        if not self.seed_dir.is_dir():
            return []
        return sorted(int(p.stem.split("_")[1]) for p in self.seed_dir.glob("round_*.npz"))

    def load_round(self, server_round: int) -> dict[str, np.ndarray]:
        """Load one round as a mapping from client keys to flat update arrays

        Raise FileNotFoundError with the available round list if the archive is missing
        """
        path = self.round_path(server_round)
        if not path.exists():
            raise FileNotFoundError(
                f"no observations for round {server_round} at {path}. "
                f"Captured rounds: {self.captured_rounds()}"
            )
        with np.load(path) as data:
            return {k: data[k] for k in data.files}

    def record_globals(self, server_round: int, arrays: Sequence[np.ndarray]) -> Path | None:
        """Store the global parameters sent to clients at the start of a captured round
        """
        if not self.should_capture(server_round):
            return None
        self.seed_dir.mkdir(parents=True, exist_ok=True)
        path = self.seed_dir / f"global_{server_round:04d}.npz"
        save = np.savez_compressed if self.compress else np.savez
        save(path, **{f"p{i}": np.asarray(a, dtype=np.float32) for i, a in enumerate(arrays)})
        return path

    def load_globals(self, server_round: int) -> list[np.ndarray]:
        path = self.seed_dir / f"global_{server_round:04d}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"no global parameters stored for round {server_round} at {path}"
            )
        with np.load(path) as d:
            return [d[k] for k in sorted(d.files, key=lambda k: int(k[1:]))]

    def is_complete(self, expected_rounds, expected_globals=None) -> bool:
        """Check that all expected update and global archives exist and are nonempty
        """
        expected_rounds = list(expected_rounds)
        if not expected_rounds:
            return False
        expected_globals = (list(expected_globals) if expected_globals is not None
                            else expected_rounds)

        def ok(path):
            return path.exists() and path.stat().st_size > 0

        if not all(ok(self.round_path(r)) for r in expected_rounds):
            return False
        return all(ok(self.seed_dir / f"global_{r:04d}.npz") for r in expected_globals)

    def has_globals(self) -> bool:
        return any(self.seed_dir.glob("global_*.npz")) if self.seed_dir.is_dir() else False

    def load_round_layers(self, server_round: int) -> dict[str, dict[str, np.ndarray]]:
        """Load one round as {client_key: {tensor_name: tensor}}

        Use the layer manifest to restore the captured tensor layout
        Raise RuntimeError when no layer specification is available
        """
        spec = self.layer_spec()
        if spec is None:
            raise RuntimeError(f"no layer manifest at {self.manifest_path}")
        return {cid: spec.unflatten(flat) for cid, flat in self.load_round(server_round).items()}

    def nbytes(self) -> int:
        """sum this seed's round-archive sizes, excluding global archives and the manifest"""
        return sum(p.stat().st_size for p in self.seed_dir.glob("round_*.npz"))


def latest_at_checkpoints(
    per_round: Mapping[int, Mapping[str, np.ndarray]],
    checkpoints: Sequence[int],
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, dict[int, int]]]:
    """Select each client's latest captured update at or before every checkpoint

    per_round maps round numbers to client-update mappings
    Return ({client: {checkpoint: update}}, {client: {checkpoint: age}}),
    where age is the checkpoint minus the update's source round
    """
    rounds = sorted(per_round)
    obs: dict[str, dict[int, np.ndarray]] = {}
    age: dict[str, dict[int, int]] = {}
    seen: dict[str, tuple[int, np.ndarray]] = {}   # client -> (latest source round, update)

    for ckpt in sorted(checkpoints):
        for r in rounds:
            if r > ckpt:
                break
            for cid, up in per_round[r].items():
                prev = seen.get(cid)
                if prev is None or r > prev[0]:
                    seen[cid] = (r, up)
        for cid, (r, up) in seen.items():
            obs.setdefault(cid, {})[ckpt] = up
            age.setdefault(cid, {})[ckpt] = ckpt - r
    return obs, age

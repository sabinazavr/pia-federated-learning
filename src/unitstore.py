"""Store each work unit in a separate JSON file and rebuild roll-ups from them
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable


def _tmp_for(path: Path) -> Path:
    """Return a hidden temporary path containing the writer's process ID

    Separate processes use different paths for the same destination
    Repeated calls within one process return the same path
    """
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def write_unit(path: str | Path, obj: Any) -> Path:
    """Write obj as JSON and return the destination path

    Create parent directories and replace the destination only after writing
    Convert values unsupported by JSON to strings
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_for(path)
    tmp.write_text(json.dumps(obj, default=str))
    os.replace(tmp, path)                      # replace only after writing
    return path


def read_units(directory: str | Path, pattern: str,
               key: Callable[[Any], Any] | None = None) -> list[Any]:
    """Read matching JSON files, skipping empty files

    Read in path order, then sort by key if supplied
    The pattern must exclude temporary files, which may contain unfinished JSON
    Invalid JSON and file access errors propagate to the caller
    """
    out = []
    for f in sorted(Path(directory).glob(pattern)):
        if f.stat().st_size == 0:
            continue
        out.append(json.loads(f.read_text()))
    if key is not None:
        out.sort(key=key)
    return out


def write_rollup(path: str | Path, records: Iterable[Any]) -> Path:
    """Write records as a JSON list and return the destination path

    Use the same replacement method as write_unit
    """
    return write_unit(path, list(records))

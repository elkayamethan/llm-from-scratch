import hashlib
import json
import os
import numpy as np

from pathlib import Path


def file_sha256(path: Path) -> str:
    """Returns the sha256 hex digest of a file"""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def part_path(parts: Path, index: int) -> Path:
    """Returns the file of part 'index'"""

    return parts / f"{index:06d}.npz"


def save_part(path: Path, **arrays: np.ndarray) -> None:
    """Writes a part's arrays, so that the file exists only once it is complete"""

    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def check_parts(parts: Path, settings: dict) -> None:
    """Starts parts with a settings.json, or checks that a rerun keeps the settings the parts were made with"""

    parts.mkdir(parents=True, exist_ok=True)
    path = parts / "settings.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(key for key in stored.keys() | settings.keys() if stored.get(key) != settings.get(key))
        if changed:
            raise ValueError(f"a rerun must keep the settings of the parts in {parts}, received: {changed}")
    else:
        path.write_text(json.dumps(settings), encoding="utf-8")

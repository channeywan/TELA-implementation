from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import os
import pickle
import tempfile


def _atomic_replace(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_pickle_bundle(artifacts: Mapping[Path, Any]) -> None:
    """Atomically replace every pickle in a model bundle."""
    for path, value in artifacts.items():
        _atomic_replace(
            path,
            lambda handle, value=value: pickle.dump(
                value, handle, protocol=pickle.HIGHEST_PROTOCOL
            ),
        )


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)

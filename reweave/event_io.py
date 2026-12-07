from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from .types import EventBatch


def concatenate_event_batches(batches: Sequence[EventBatch]) -> EventBatch:
    """Merge contiguous frame intervals while retaining sensor timestamps."""
    values = tuple(batches)
    if not values:
        raise ValueError("at least one event batch is required")
    for previous, current in zip(values, values[1:]):
        tolerance = max(1.0, 1.0e-6 * max(abs(previous.t1), abs(current.t0)))
        if abs(previous.t1 - current.t0) > tolerance:
            raise ValueError(
                "event batches are not contiguous: "
                f"{previous.t1} != {current.t0}"
            )
    return EventBatch(
        x=np.concatenate([batch.x for batch in values]),
        y=np.concatenate([batch.y for batch in values]),
        t=np.concatenate([batch.t for batch in values]),
        p=np.concatenate([batch.p for batch in values]),
        t0=values[0].t0,
        t1=values[-1].t1,
    )


def _matrix_to_arrays(matrix: np.ndarray, columns: Sequence[str]) -> tuple[np.ndarray, ...]:
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[1] < len(columns):
        raise ValueError(f"event matrix has invalid shape {matrix.shape}")
    index = {name: columns.index(name) for name in ("x", "y", "t", "p")}
    return tuple(matrix[:, index[name]] for name in ("x", "y", "t", "p"))


def load_event_batch(
    path: str | Path,
    t0: float | None = None,
    t1: float | None = None,
    columns: Sequence[str] = ("t", "x", "y", "p"),
) -> EventBatch:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if all(key in data for key in ("x", "y", "t", "p")):
                x, y, t, p = (data[key] for key in ("x", "y", "t", "p"))
            elif "events" in data:
                x, y, t, p = _matrix_to_arrays(data["events"], columns)
            else:
                raise ValueError(f"{path} has neither x/y/t/p arrays nor an events matrix")
            stored_t0 = float(data["t0"]) if "t0" in data else None
            stored_t1 = float(data["t1"]) if "t1" in data else None
    elif suffix == ".npy":
        x, y, t, p = _matrix_to_arrays(np.load(path, allow_pickle=False), columns)
        stored_t0 = stored_t1 = None
    elif suffix in (".csv", ".txt"):
        delimiter = "," if suffix == ".csv" else None
        x, y, t, p = _matrix_to_arrays(np.loadtxt(path, delimiter=delimiter), columns)
        stored_t0 = stored_t1 = None
    elif suffix in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "r") as data:
            if all(key in data for key in ("x", "y", "t", "p")):
                x, y, t, p = (data[key][...] for key in ("x", "y", "t", "p"))
            elif "events" in data:
                x, y, t, p = _matrix_to_arrays(data["events"][...], columns)
            else:
                raise ValueError(f"unsupported HDF5 schema in {path}")
            stored_t0 = float(data.attrs["t0"]) if "t0" in data.attrs else None
            stored_t1 = float(data.attrs["t1"]) if "t1" in data.attrs else None
    else:
        raise ValueError(f"unsupported event file extension: {suffix}")
    t = np.asarray(t, dtype=np.float64)
    if t.size == 0 and (t0 is None or t1 is None):
        raise ValueError("empty event input requires explicit t0 and t1")
    start = float(t0 if t0 is not None else stored_t0 if stored_t0 is not None else np.min(t))
    end = float(t1 if t1 is not None else stored_t1 if stored_t1 is not None else np.max(t))
    if end <= start:
        end = start + 1.0
    return EventBatch(x=x, y=y, t=t, p=p, t0=start, t1=end)


class DirectoryEventProvider:
    def __init__(
        self,
        directory: str | Path,
        pattern: str = "{frame:06d}.npz",
        columns: Sequence[str] = ("t", "x", "y", "p"),
    ) -> None:
        self.directory = Path(directory)
        self.pattern = pattern
        self.columns = tuple(columns)

    @lru_cache(maxsize=32)
    def get(self, frame_id: int) -> EventBatch | None:
        path = self.directory / self.pattern.format(frame=frame_id)
        if not path.exists():
            return None
        return load_event_batch(path, columns=self.columns)

    def get_window(self, destination_frame: int, gap: int) -> EventBatch | None:
        if gap < 1:
            raise ValueError("gap must be positive")
        batches = [
            self.get(frame_id)
            for frame_id in range(destination_frame - gap + 1, destination_frame + 1)
        ]
        if any(batch is None for batch in batches):
            return None
        return concatenate_event_batches(
            [batch for batch in batches if batch is not None]
        )

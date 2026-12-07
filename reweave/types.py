from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


def as_box(box: Iterable[float]) -> np.ndarray:
    value = np.asarray(tuple(box), dtype=np.float64)
    if value.shape != (4,):
        raise ValueError(f"box must have shape (4,), got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError("box contains a non-finite value")
    if value[2] <= value[0] or value[3] <= value[1]:
        raise ValueError(f"invalid xyxy box: {value.tolist()}")
    return value


def xywh_to_xyxy(box: Iterable[float]) -> np.ndarray:
    x, y, w, h = np.asarray(tuple(box), dtype=np.float64)
    return as_box((x, y, x + w, y + h))


def xyxy_to_xywh(box: Iterable[float]) -> np.ndarray:
    x1, y1, x2, y2 = as_box(box)
    return np.asarray((x1, y1, x2 - x1, y2 - y1), dtype=np.float64)


@dataclass(frozen=True)
class Detection:
    box: np.ndarray
    score: float
    class_id: int
    source_index: int = -1
    appearance: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "box", as_box(self.box))
        if not np.isfinite(self.score):
            raise ValueError("detection score must be finite")
        if self.score < 0.0 or self.score > 1.0:
            raise ValueError(f"detection score must be in [0, 1], got {self.score}")
        if self.appearance is not None:
            appearance = np.asarray(self.appearance, dtype=np.float32).reshape(-1)
            if not appearance.size or not np.all(np.isfinite(appearance)):
                raise ValueError("detection appearance must be finite and non-empty")
            object.__setattr__(self, "appearance", appearance)


@dataclass(frozen=True)
class EventBatch:
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    p: np.ndarray
    t0: float
    t1: float

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=np.float64).reshape(-1)
        y = np.asarray(self.y, dtype=np.float64).reshape(-1)
        t = np.asarray(self.t, dtype=np.float64).reshape(-1)
        p = np.asarray(self.p).reshape(-1)
        if not (len(x) == len(y) == len(t) == len(p)):
            raise ValueError("event arrays must have equal length")
        if self.t1 <= self.t0:
            raise ValueError(f"event interval must satisfy t1 > t0, got {self.t0}, {self.t1}")
        if len(x) and not (
            np.all(np.isfinite(x))
            and np.all(np.isfinite(y))
            and np.all(np.isfinite(t))
        ):
            raise ValueError("event arrays contain non-finite values")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "p", p.astype(np.int8, copy=False))

    @classmethod
    def empty(cls, t0: float, t1: float) -> "EventBatch":
        empty = np.empty(0, dtype=np.float64)
        return cls(empty, empty, empty, empty.astype(np.int8), t0, t1)

    @property
    def count(self) -> int:
        return int(self.x.size)


@dataclass(frozen=True)
class TrackOutput:
    frame_id: int
    track_id: int
    box: np.ndarray
    score: float
    class_id: int
    association: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "box", as_box(self.box))

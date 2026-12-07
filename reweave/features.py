from __future__ import annotations

from pathlib import Path

import numpy as np



class QueryFeatureProvider:
    def __init__(self, path: str | Path) -> None:
        with np.load(Path(path), allow_pickle=False) as data:
            self.features = np.asarray(data["features"], dtype=np.float32)
            self.frame_offsets = np.asarray(data["frame_offsets"], dtype=np.int64)
            self.query_indices = np.asarray(data["query_indices"], dtype=np.int16)
            self.first_frame = int(data["first_frame"])
            self.modality_dimensions = (
                tuple(int(value) for value in data["modality_dimensions"])
                if "modality_dimensions" in data.files
                else None
            )
        if self.features.ndim != 2:
            raise ValueError("query features must be a matrix")
        if self.frame_offsets.ndim != 1 or len(self.frame_offsets) < 2:
            raise ValueError("query feature frame offsets are invalid")
        if self.frame_offsets[0] != 0 or self.frame_offsets[-1] != len(self.features):
            raise ValueError("query feature offsets do not span the feature matrix")
        if len(self.query_indices) != len(self.features):
            raise ValueError("query index/feature length mismatch")
        if (
            self.modality_dimensions is not None
            and sum(self.modality_dimensions) != self.features.shape[1]
        ):
            raise ValueError("modality dimensions do not span query features")

    @property
    def dimension(self) -> int:
        return int(self.features.shape[1])

    def get(self, frame_id: int, source_index: int) -> np.ndarray | None:
        frame_index = int(frame_id) - self.first_frame
        if not 0 <= frame_index + 1 < len(self.frame_offsets):
            return None
        start = int(self.frame_offsets[frame_index])
        stop = int(self.frame_offsets[frame_index + 1])
        index = start + int(source_index)
        if not start <= index < stop:
            return None
        return self.features[index]

    def get_query_index(self, frame_id: int, source_index: int) -> int | None:
        frame_index = int(frame_id) - self.first_frame
        if not 0 <= frame_index + 1 < len(self.frame_offsets):
            return None
        start = int(self.frame_offsets[frame_index])
        stop = int(self.frame_offsets[frame_index + 1])
        index = start + int(source_index)
        if not start <= index < stop:
            return None
        return int(self.query_indices[index])

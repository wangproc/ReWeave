from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .candidate_quality import candidate_quality_scalars
from .matching import iou_matrix
from .types import Detection, as_box


LATTICE_NODE_SCALAR_NAMES = (
    "detector_score",
    "class_is_car",
    "center_x",
    "center_y",
    "log_width",
    "log_height",
    "log_area_fraction",
    "border_proximity",
    "query_index_fraction",
    "frame_candidate_count",
    "frame_fraction",
    "score_rank_fraction",
    "same_class_count",
    "maximum_peer_iou",
    "overlapping_peer_count",
    "overlap_score_margin",
)


def lattice_node_scalars(
    detections: Sequence[Detection],
    index: int,
    query_index: int,
    frame_id: int,
    maximum_frame: int,
    sensor_width: int = 346,
    sensor_height: int = 260,
) -> np.ndarray:
    if not 0 <= index < len(detections):
        raise IndexError(index)
    detection = detections[index]
    base = candidate_quality_scalars(
        detection,
        query_index,
        len(detections),
        sensor_width,
        sensor_height,
    )
    same_class = [
        candidate_index
        for candidate_index, item in enumerate(detections)
        if item.class_id == detection.class_id
    ]
    scores = np.asarray([detections[item].score for item in same_class])
    rank = 1 + int(np.sum(scores > detection.score))
    peers = [item for item in same_class if item != index]
    maximum_iou = 0.0
    overlap_count = 0
    overlap_score = 0.0
    if peers:
        overlaps = iou_matrix(
            detection.box[None], np.stack([detections[item].box for item in peers])
        )[0]
        maximum_iou = float(np.max(overlaps))
        overlapping = overlaps >= 0.50
        overlap_count = int(np.sum(overlapping))
        if np.any(overlapping):
            overlap_score = max(
                float(detections[peers[item]].score)
                for item in np.flatnonzero(overlapping)
            )
    extra = np.asarray(
        (
            frame_id / max(int(maximum_frame), 1),
            rank / max(len(same_class), 1),
            min(len(same_class), 100) / 100.0,
            maximum_iou,
            min(overlap_count, 20) / 20.0,
            float(detection.score) - overlap_score,
        ),
        dtype=np.float32,
    )
    return np.concatenate((base, extra)).astype(np.float32, copy=False)


def encode_box_delta(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = as_box(source)
    target = as_box(target)
    source_size = np.maximum(source[2:] - source[:2], 1.0)
    target_size = np.maximum(target[2:] - target[:2], 1.0)
    source_center = (source[:2] + source[2:]) * 0.5
    target_center = (target[:2] + target[2:]) * 0.5
    return np.asarray(
        (
            (target_center[0] - source_center[0]) / source_size[0],
            (target_center[1] - source_center[1]) / source_size[1],
            np.log(target_size[0] / source_size[0]),
            np.log(target_size[1] / source_size[1]),
        ),
        dtype=np.float32,
    )


def decode_box_delta(source: np.ndarray, delta: np.ndarray) -> np.ndarray:
    source = as_box(source)
    delta = np.asarray(delta, dtype=np.float64).reshape(4)
    source_size = np.maximum(source[2:] - source[:2], 1.0)
    source_center = (source[:2] + source[2:]) * 0.5
    target_center = source_center + np.clip(delta[:2], -2.0, 2.0) * source_size
    target_size = source_size * np.exp(np.clip(delta[2:], -2.0, 2.0))
    return np.concatenate((target_center - target_size * 0.5, target_center + target_size * 0.5))


class LatticeNodeNetwork:
    @staticmethod
    def build(query_dim: int, aps_dim: int, dvs_dim: int, scalar_dim: int):
        import torch
        from torch import nn
        from torch.nn import functional

        class Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.query = nn.Sequential(
                    nn.Linear(query_dim, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU()
                )
                self.aps = nn.Sequential(
                    nn.Linear(aps_dim, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU()
                )
                self.dvs = nn.Sequential(
                    nn.Linear(dvs_dim, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU()
                )
                self.scalar = nn.Sequential(nn.Linear(scalar_dim, 64), nn.GELU())
                self.fusion = nn.Sequential(
                    nn.Linear(448, 384),
                    nn.GELU(),
                    nn.Dropout(0.10),
                    nn.Linear(384, 192),
                    nn.GELU(),
                )
                self.validity = nn.Linear(192, 1)
                self.iou = nn.Linear(192, 1)
                self.box = nn.Linear(192, 4)

            def forward(self, query, aps, dvs, scalars):
                query = self.query(functional.normalize(query, dim=-1, eps=1.0e-6))
                aps = self.aps(functional.normalize(aps, dim=-1, eps=1.0e-6))
                dvs = self.dvs(functional.normalize(dvs, dim=-1, eps=1.0e-6))
                scalar = self.scalar(scalars)
                hidden = self.fusion(
                    torch.cat((query, aps, dvs, torch.abs(aps - dvs), aps * dvs, scalar), dim=-1)
                )
                return (
                    self.validity(hidden).squeeze(-1),
                    torch.sigmoid(self.iou(hidden).squeeze(-1)),
                    self.box(hidden),
                )

        return Network()


class LatticeNodeRanker:
    def __init__(self, artifact: dict[str, Any]) -> None:
        if artifact.get("format_version") != 1:
            raise ValueError("unsupported lattice-node artifact")
        if tuple(artifact.get("scalar_names", ())) != LATTICE_NODE_SCALAR_NAMES:
            raise ValueError("lattice-node scalar schema mismatch")
        self.dimensions = tuple(int(value) for value in artifact["dimensions"])
        self.scalar_mean = np.asarray(artifact["scalar_mean"], dtype=np.float32)
        self.scalar_scale = np.asarray(artifact["scalar_scale"], dtype=np.float32)
        self.prior_logit_shift = float(artifact.get("prior_logit_shift", 0.0))
        self.model = LatticeNodeNetwork.build(
            self.dimensions[0], self.dimensions[1], self.dimensions[2], len(self.scalar_mean)
        )
        self.model.load_state_dict(artifact["state_dict"])
        self.model.eval()

    @classmethod
    def load(cls, path: str | Path) -> "LatticeNodeRanker":
        import torch

        return cls(torch.load(Path(path), map_location="cpu"))

    def predict(
        self,
        queries: np.ndarray,
        aps: np.ndarray,
        dvs: np.ndarray,
        scalars: np.ndarray,
        batch_size: int = 8192,
        device: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch

        arrays = tuple(np.asarray(value, dtype=np.float32) for value in (queries, aps, dvs))
        scalars = np.asarray(scalars, dtype=np.float32)
        expected = self.dimensions
        if any(value.shape != (len(scalars), dimension) for value, dimension in zip(arrays, expected)):
            raise ValueError("lattice-node feature shape mismatch")
        if scalars.shape[1:] != (len(self.scalar_mean),):
            raise ValueError("lattice-node scalar shape mismatch")
        normalized = (scalars - self.scalar_mean) / self.scalar_scale
        self.model.to(device)
        probabilities, qualities, deltas = [], [], []
        with torch.inference_mode():
            for start in range(0, len(scalars), batch_size):
                stop = min(start + batch_size, len(scalars))
                logits, quality, delta = self.model(
                    *(torch.from_numpy(value[start:stop]).to(device) for value in arrays),
                    torch.from_numpy(normalized[start:stop]).to(device),
                )
                logits = logits + self.prior_logit_shift
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
                qualities.append(quality.cpu().numpy())
                deltas.append(delta.cpu().numpy())
        return (
            np.concatenate(probabilities).astype(np.float64),
            np.concatenate(qualities).astype(np.float64),
            np.concatenate(deltas).astype(np.float64),
        )

from __future__ import annotations
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .matching import gated_assignment, iou_matrix
from .types import as_box, xywh_to_xyxy, xyxy_to_xywh


@dataclass(frozen=True)
class MotRow:
    frame_id: int
    object_id: int
    box: np.ndarray
    score: float
    class_id: int
    source_index: int

    def __post_init__(self) -> None:
        object.__setattr__(self, 'box', as_box(self.box))

def read_rows(path: Path, ground_truth: bool=False) -> dict[int, list[MotRow]]:
    grouped: dict[int, list[MotRow]] = defaultdict(list)
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        for (line_number, values) in enumerate(csv.reader(handle), 1):
            if not values:
                continue
            if len(values) < 8:
                raise ValueError(f'{path}:{line_number}: expected at least 8 columns')
            frame_id = int(float(values[0]))
            object_id = int(float(values[1]))
            class_id = int(float(values[7]))
            if class_id not in (1, 3):
                continue
            score = float(values[6])
            grouped[frame_id].append(MotRow(frame_id=frame_id, object_id=object_id, box=xywh_to_xyxy((float(value) for value in values[2:6])), score=score, class_id=class_id, source_index=len(grouped[frame_id])))
    return dict(grouped)

def match_rows(ground_truth: list[MotRow], candidates: list[MotRow], min_iou: float, class_aware: bool) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    if not ground_truth or not candidates:
        return ([], list(range(len(ground_truth))), list(range(len(candidates))))
    gt_boxes = np.stack([row.box for row in ground_truth])
    candidate_boxes = np.stack([row.box for row in candidates])
    overlaps = iou_matrix(gt_boxes, candidate_boxes)
    cost = 1.0 - overlaps
    if class_aware:
        for (gt_index, gt_row) in enumerate(ground_truth):
            for (candidate_index, candidate) in enumerate(candidates):
                if gt_row.class_id != candidate.class_id:
                    cost[gt_index, candidate_index] = np.inf
    (assignments, unmatched_gt, unmatched_candidates) = gated_assignment(cost, 1.0 - min_iou)
    return ([(gt_index, candidate_index, float(overlaps[gt_index, candidate_index])) for (gt_index, candidate_index) in assignments], unmatched_gt, unmatched_candidates)

def write_rows(path: Path, rows: list[MotRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        for row in sorted(rows, key=lambda item: (item.frame_id, item.object_id)):
            (x, y, width, height) = xyxy_to_xywh(row.box)
            writer.writerow((row.frame_id, row.object_id, f'{x:.3f}', f'{y:.3f}', f'{width:.3f}', f'{height:.3f}', f'{row.score:.7f}', row.class_id, 1))

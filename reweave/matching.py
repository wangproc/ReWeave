from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    boxes_a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    boxes_b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    size = np.maximum(bottom_right - top_left, 0.0)
    intersection = size[..., 0] * size[..., 1]
    area_a = np.prod(np.maximum(boxes_a[:, 2:] - boxes_a[:, :2], 0.0), axis=1)
    area_b = np.prod(np.maximum(boxes_b[:, 2:] - boxes_b[:, :2], 0.0), axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def gated_assignment(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    cost = np.asarray(cost, dtype=np.float64)
    rows, cols = cost.shape if cost.ndim == 2 else (0, 0)
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    valid = np.isfinite(cost) & (cost <= max_cost)
    if not np.any(valid):
        return [], list(range(rows)), list(range(cols))
    # scipy raises on a matrix containing an infeasible all-inf row/column.
    # A finite sentinel lets Hungarian optimize the feasible edges; sentinel
    # assignments are discarded below and remain unmatched.
    sentinel = max(float(max_cost), 0.0) + max(1.0, abs(float(max_cost))) * 1.0e6
    feasible_cost = np.where(valid, cost, sentinel)
    row_indices, col_indices = linear_sum_assignment(feasible_cost)
    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for row, col in zip(row_indices.tolist(), col_indices.tolist()):
        if valid[row, col]:
            matches.append((row, col))
            matched_rows.add(row)
            matched_cols.add(col)
    return (
        matches,
        [row for row in range(rows) if row not in matched_rows],
        [col for col in range(cols) if col not in matched_cols],
    )

#!/usr/bin/env python3
"""Build multimodal candidate-node supervision for ReWeave."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reweave.io import match_rows, read_rows
from reweave.observation import (
    LATTICE_NODE_SCALAR_NAMES,
    encode_box_delta,
    lattice_node_scalars,
)
from reweave.features import QueryFeatureProvider
from reweave.types import Detection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-split", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--query-features", type=Path, required=True)
    parser.add_argument("--roi-features", type=Path, required=True)
    parser.add_argument("--sequences-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.01)
    parser.add_argument("--match-iou", type=float, default=0.50)
    parser.add_argument("--sensor-width", type=int, default=346)
    parser.add_argument("--sensor-height", type=int, default=260)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    names = [
        line.strip()
        for line in args.sequences_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    query_parts, aps_parts, dvs_parts, scalar_parts = [], [], [], []
    label_parts, iou_parts, delta_parts = [], [], []
    sequence_parts, frame_parts, source_parts = [], [], []
    box_parts, score_parts, class_parts = [], [], []
    reports = []
    dimensions = None
    for sequence_index, name in enumerate(names):
        sequence = args.dataset_split / name
        detection_path = args.detections / f"{name}.txt"
        query_provider = QueryFeatureProvider(args.query_features / f"{name}.npz")
        roi_provider = QueryFeatureProvider(args.roi_features / f"{name}.npz")
        if roi_provider.modality_dimensions is None:
            raise ValueError(f"missing modality dimensions for {name}")
        if dimensions is None:
            dimensions = (query_provider.dimension, *roi_provider.modality_dimensions)
        elif dimensions != (query_provider.dimension, *roi_provider.modality_dimensions):
            raise ValueError(f"feature dimension mismatch for {name}")
        ground_truth = read_rows(sequence / "gt" / "gt.txt", ground_truth=True)
        detections = read_rows(detection_path)
        maximum_frame = max(set(ground_truth) | set(detections))
        counts = {"candidates": 0, "positive": 0}
        for frame_id in sorted(set(ground_truth) | set(detections)):
            candidates = [row for row in detections.get(frame_id, ()) if row.score >= args.min_score]
            matches, _, _ = match_rows(ground_truth.get(frame_id, []), candidates, args.match_iou, True)
            matched = {candidate_index: (gt_index, overlap) for gt_index, candidate_index, overlap in matches}
            detection_values = [Detection(row.box, row.score, row.class_id) for row in candidates]
            for candidate_index, row in enumerate(candidates):
                query = query_provider.get(frame_id, row.source_index)
                roi = roi_provider.get(frame_id, row.source_index)
                query_index = query_provider.get_query_index(frame_id, row.source_index)
                if query is None or roi is None or query_index is None:
                    raise ValueError(f"missing feature {name} frame={frame_id} row={row.source_index}")
                aps_dim, dvs_dim = roi_provider.modality_dimensions
                target = matched.get(candidate_index)
                if target is None:
                    label, overlap, delta = 0, 0.0, np.zeros(4, dtype=np.float32)
                else:
                    gt_index, overlap = target
                    label = 1
                    delta = encode_box_delta(row.box, ground_truth[frame_id][gt_index].box)
                query_parts.append(query.astype(np.float16, copy=False))
                aps_parts.append(roi[:aps_dim].astype(np.float16, copy=False))
                dvs_parts.append(roi[aps_dim : aps_dim + dvs_dim].astype(np.float16, copy=False))
                scalar_parts.append(
                    lattice_node_scalars(
                        detection_values, candidate_index, query_index, frame_id, maximum_frame,
                        args.sensor_width, args.sensor_height,
                    )
                )
                label_parts.append(label)
                iou_parts.append(overlap)
                delta_parts.append(delta)
                sequence_parts.append(sequence_index)
                frame_parts.append(frame_id)
                source_parts.append(row.source_index)
                box_parts.append(row.box.astype(np.float32, copy=False))
                score_parts.append(row.score)
                class_parts.append(row.class_id)
                counts["candidates"] += 1
                counts["positive"] += label
        reports.append({"sequence": name, **counts})
        print(json.dumps(reports[-1]), flush=True)
    if dimensions is None or not label_parts:
        raise ValueError("empty lattice node dataset")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        queries=np.stack(query_parts).astype(np.float16),
        aps=np.stack(aps_parts).astype(np.float16),
        dvs=np.stack(dvs_parts).astype(np.float16),
        scalars=np.stack(scalar_parts).astype(np.float32),
        labels=np.asarray(label_parts, dtype=np.int8),
        target_iou=np.asarray(iou_parts, dtype=np.float32),
        target_delta=np.stack(delta_parts).astype(np.float32),
        sequences=np.asarray(sequence_parts, dtype=np.int16),
        sequence_names=np.asarray(names),
        frame_ids=np.asarray(frame_parts, dtype=np.int32),
        source_indices=np.asarray(source_parts, dtype=np.int16),
        boxes=np.stack(box_parts).astype(np.float32),
        scores=np.asarray(score_parts, dtype=np.float32),
        classes=np.asarray(class_parts, dtype=np.int8),
        scalar_names=np.asarray(LATTICE_NODE_SCALAR_NAMES),
        dimensions=np.asarray(dimensions, dtype=np.int16),
    )
    report = {
        "output": str(args.output.resolve()),
        "candidates": len(label_parts),
        "positive": int(np.sum(label_parts)),
        "positive_rate": float(np.mean(label_parts)),
        "dimensions": list(dimensions),
        "sequences": reports,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("candidates", "positive", "positive_rate", "dimensions")}))


if __name__ == "__main__":
    main()

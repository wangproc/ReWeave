#!/usr/bin/env python3
"""Build GT-identity observations from cached multimodal ROI descriptors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reweave.io import match_rows, read_rows
from reweave.features import QueryFeatureProvider


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-split", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--sequences-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.10)
    parser.add_argument("--match-iou", type=float, default=0.50)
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
    features = []
    identity_keys = []
    frame_ids = []
    sequence_ids = []
    reports = []
    for sequence_index, name in enumerate(names):
        gt = read_rows(args.dataset_split / name / "gt" / "gt.txt", True)
        detections = read_rows(args.detections / f"{name}.txt")
        provider = QueryFeatureProvider(args.features / f"{name}.npz")
        before = len(features)
        identities = set()
        for frame_id in sorted(set(gt) | set(detections)):
            candidates = [
                row for row in detections.get(frame_id, []) if row.score >= args.min_score
            ]
            matches, _, _ = match_rows(
                gt.get(frame_id, []), candidates, args.match_iou, True
            )
            for gt_index, candidate_index, _ in matches:
                ground_truth = gt[frame_id][gt_index]
                candidate = candidates[candidate_index]
                value = provider.get(frame_id, candidate.source_index)
                if value is None:
                    raise ValueError(
                        f"missing appearance {name} frame={frame_id} source={candidate.source_index}"
                    )
                key = f"{sequence_index}:{ground_truth.object_id}"
                features.append(value.astype(np.float16, copy=False))
                identity_keys.append(key)
                frame_ids.append(frame_id)
                sequence_ids.append(sequence_index)
                identities.add(key)
        reports.append(
            {
                "sequence": name,
                "observations": len(features) - before,
                "identities": len(identities),
            }
        )
        print(name, reports[-1], flush=True)
    unique_keys, labels = np.unique(np.asarray(identity_keys), return_inverse=True)
    counts = np.bincount(labels)
    retained_identities = np.flatnonzero(counts >= 2)
    retained_mask = np.isin(labels, retained_identities)
    remap = np.full(len(counts), -1, dtype=np.int32)
    remap[retained_identities] = np.arange(len(retained_identities), dtype=np.int32)
    arrays = {
        "features": np.stack(features)[retained_mask].astype(np.float16),
        "labels": remap[labels[retained_mask]],
        "frames": np.asarray(frame_ids, dtype=np.int32)[retained_mask],
        "sequences": np.asarray(sequence_ids, dtype=np.int16)[retained_mask],
        "identity_keys": unique_keys[retained_identities],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    report = {
        "observations": len(arrays["labels"]),
        "identities": len(arrays["identity_keys"]),
        "dimension": arrays["features"].shape[1],
        "sequences": reports,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("observations", "identities", "dimension")}))


if __name__ == "__main__":
    main()

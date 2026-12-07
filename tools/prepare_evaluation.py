#!/usr/bin/env python3
"""Convert FEMOT ground truth and class-aware results to TrackEval layout."""

from __future__ import annotations

import argparse
import configparser
import csv
from pathlib import Path


SELECTED_CLASSES = {1, 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-split", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.reader(handle) if row]


def write_rows(path: Path, rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


def sequence_length(sequence: Path, gt_rows: list[list[str]]) -> int:
    ini_path = sequence / "seqinfo.ini"
    if ini_path.is_file():
        config = configparser.ConfigParser()
        config.read(ini_path, encoding="utf-8")
        if config.has_option("Sequence", "seqLength"):
            return config.getint("Sequence", "seqLength")
    frames = [int(float(row[0])) for row in gt_rows]
    return max(frames, default=0)


def main() -> None:
    args = parse_args()
    selected_classes = SELECTED_CLASSES
    dataset_split = args.dataset_split.resolve()
    prediction_dir = args.predictions.resolve()
    root = args.output_root.resolve()
    challenge_name = "FEMOT-test-combined"
    gt_root = root / "gt" / challenge_name
    tracker_root = root / "trackers" / challenge_name / "ReWeave" / "data"
    sequence_names = (Path(__file__).resolve().parents[1] / 'configs/test20.txt').read_text().splitlines()
    missing = [name for name in sequence_names if not (dataset_split / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"sequences not found under {dataset_split}: {missing}")
    if not sequence_names:
        raise ValueError(f"no sequence directories under {dataset_split}")
    summary = []
    for name in sequence_names:
        sequence = dataset_split / name
        source_gt = sequence / "gt" / "gt.txt"
        source_prediction = prediction_dir / f"{name}.txt"
        if not source_gt.is_file():
            raise FileNotFoundError(source_gt)
        if not source_prediction.is_file():
            raise FileNotFoundError(source_prediction)
        gt_source_rows = read_rows(source_gt)
        gt_rows = []
        for row in gt_source_rows:
            if len(row) < 8:
                raise ValueError(f"{source_gt}: GT row has fewer than 8 columns")
            if int(float(row[7])) not in selected_classes:
                continue
            visibility = row[8] if len(row) > 8 else "1"
            gt_rows.append([*row[:6], row[6], 1, visibility])
        prediction_rows = []
        for row in read_rows(source_prediction):
            if len(row) < 7:
                raise ValueError(f"{source_prediction}: result row has fewer than 7 columns")
            if len(row) >= 8 and int(float(row[7])) not in selected_classes:
                continue
            prediction_rows.append([*row[:7], 1, -1, -1])
        target_sequence = gt_root / name
        write_rows(target_sequence / "gt" / "gt.txt", gt_rows)
        write_rows(tracker_root / f"{name}.txt", prediction_rows)
        length = sequence_length(sequence, gt_source_rows)
        seqinfo = (
            "[Sequence]\n"
            f"name={name}\n"
            f"seqLength={length}\n"
            "imWidth=1\n"
            "imHeight=1\n"
            "imExt=.jpg\n"
            "frameRate=25\n"
        )
        (target_sequence / "seqinfo.ini").write_text(seqinfo, encoding="utf-8")
        summary.append((name, len(gt_rows), len(prediction_rows), length))
    seqmap = root / "gt" / "seqmaps" / f"{challenge_name}.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text("name\n" + "\n".join(sequence_names) + "\n", encoding="utf-8")
    print(f"prepared {len(summary)} sequences at {root}")
    for name, gt_count, prediction_count, length in summary:
        print(f"{name}: frames={length} gt={gt_count} predictions={prediction_count}")
    print(f"run: python tools/run_evaluation.py --trackeval-root <TrackEval> --layout-root {root}")


if __name__ == "__main__":
    main()

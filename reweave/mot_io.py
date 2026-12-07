from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .types import Detection, TrackOutput, xywh_to_xyxy, xyxy_to_xywh


def read_mot_detections(path: str | Path) -> dict[int, list[Detection]]:
    grouped: dict[int, list[Detection]] = defaultdict(list)
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row or row[0].lstrip().startswith("#"):
                continue
            if len(row) < 7:
                raise ValueError(f"{path}:{line_number} expected at least 7 columns")
            frame_id = int(float(row[0]))
            box = xywh_to_xyxy(float(value) for value in row[2:6])
            score = float(row[6])
            class_id = int(float(row[7])) if len(row) > 7 else 1
            grouped[frame_id].append(
                Detection(box=box, score=score, class_id=class_id, source_index=len(grouped[frame_id]))
            )
    return dict(grouped)


def write_mot_tracks(path: str | Path, outputs: Iterable[TrackOutput]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        for output in sorted(outputs, key=lambda item: (item.frame_id, item.track_id)):
            x, y, width, height = xyxy_to_xywh(output.box)
            writer.writerow(
                (
                    output.frame_id,
                    output.track_id,
                    f"{x:.3f}",
                    f"{y:.3f}",
                    f"{width:.3f}",
                    f"{height:.3f}",
                    f"{output.score:.6f}",
                    output.class_id,
                    1,
                )
            )


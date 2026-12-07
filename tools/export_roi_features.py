#!/usr/bin/env python3
"""Cache aligned APS/DVS ROI descriptors from a lightweight ResNet-18 trunk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18
from torchvision.ops import roi_align

from reweave.mot_io import read_mot_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-frames", type=int, default=24)
    parser.add_argument("--roi-size", type=int, default=2)
    return parser.parse_args()


def read_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(array).permute(2, 0, 1)


def main() -> None:
    args = parse_args()
    report_path = args.output.with_suffix(".json")
    if args.output.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    detections = read_mot_detections(args.detections)
    if not detections:
        raise ValueError("empty detection cache")
    name = args.sequence.name
    aps_root = args.sequence / f"{name}_aps"
    dvs_root = args.sequence / f"{name}_dvs"
    backbone = resnet18(weights=None)
    backbone.load_state_dict(torch.load(args.weights, map_location="cpu"))
    trunk = torch.nn.Sequential(
        backbone.conv1,
        backbone.bn1,
        backbone.relu,
        backbone.maxpool,
        backbone.layer1,
        backbone.layer2,
    ).to(args.device)
    trunk.eval()
    mean = torch.tensor((0.485, 0.456, 0.406), device=args.device)[None, :, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), device=args.device)[None, :, None, None]
    first_frame = min(detections)
    last_frame = max(detections)
    frame_offsets = [0]
    feature_parts = []
    query_indices = []
    frames = list(range(first_frame, last_frame + 1))
    with torch.inference_mode():
        for batch_start in range(0, len(frames), args.batch_frames):
            batch_frames = frames[batch_start : batch_start + args.batch_frames]
            aps_images = []
            dvs_images = []
            boxes = []
            for frame_id in batch_frames:
                aps_path = aps_root / f"{frame_id:05d}.jpg"
                dvs_path = dvs_root / f"{frame_id:05d}.jpg"
                if not aps_path.is_file() or not dvs_path.is_file():
                    raise FileNotFoundError(aps_path if not aps_path.is_file() else dvs_path)
                aps_images.append(read_image(aps_path))
                dvs_images.append(read_image(dvs_path))
                frame_rows = detections.get(frame_id, [])
                boxes.append(
                    torch.from_numpy(
                        np.stack([row.box for row in frame_rows]).astype(np.float32)
                    )
                    if frame_rows
                    else torch.empty((0, 4), dtype=torch.float32)
                )
                query_indices.extend(row.source_index for row in frame_rows)
                frame_offsets.append(frame_offsets[-1] + len(frame_rows))
            images = torch.cat(
                (torch.stack(aps_images), torch.stack(dvs_images)), dim=0
            ).to(args.device, dtype=torch.float32) / 255.0
            feature_maps = trunk((images - mean) / std)
            batch_size = len(batch_frames)
            device_boxes = [value.to(args.device) for value in boxes]
            aps_roi = roi_align(
                feature_maps[:batch_size],
                device_boxes,
                output_size=(args.roi_size, args.roi_size),
                spatial_scale=1.0 / 8.0,
                sampling_ratio=2,
                aligned=True,
            ).mean(dim=(2, 3))
            dvs_roi = roi_align(
                feature_maps[batch_size:],
                device_boxes,
                output_size=(args.roi_size, args.roi_size),
                spatial_scale=1.0 / 8.0,
                sampling_ratio=2,
                aligned=True,
            ).mean(dim=(2, 3))
            aps_roi = torch.nn.functional.normalize(aps_roi, dim=1)
            dvs_roi = torch.nn.functional.normalize(dvs_roi, dim=1)
            feature_parts.append(
                torch.cat((aps_roi, dvs_roi), dim=1).cpu().numpy().astype(np.float16)
            )
            print(
                json.dumps(
                    {
                        "sequence": name,
                        "last_frame": batch_frames[-1],
                        "rows": frame_offsets[-1],
                    }
                ),
                flush=True,
            )
    features = np.concatenate(feature_parts)
    if len(features) != frame_offsets[-1]:
        raise ValueError("ROI feature row count mismatch")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        features=features,
        frame_offsets=np.asarray(frame_offsets, dtype=np.int64),
        query_indices=np.asarray(query_indices, dtype=np.int16),
        first_frame=np.int64(first_frame),
        modality_dimensions=np.asarray((128, 128), dtype=np.int16),
    )
    report = {
        "sequence": name,
        "frames": len(frames),
        "rows": len(features),
        "dimension": features.shape[1],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()

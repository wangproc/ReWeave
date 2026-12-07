#!/usr/bin/env python3
"""Export independent per-frame detections from the official FEMOTR network.

Each frame is evaluated with an empty TrackInstances object.  Consequently the
cached detections do not contain historical track-query input and can be used
to compare association methods fairly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np


FEMOT_CLASS_IDS = (1, 3)  # official model indices: pedestrian=0, car=1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--feature-output-dir",
        type=Path,
        help="optional per-sequence cache of final decoder query features",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=0.01)
    parser.add_argument("--image-height", type=int, default=800)
    parser.add_argument("--image-width", type=int, default=1536)
    parser.add_argument("--sequences", nargs="*")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip a sequence only when both detection and feature products exist",
    )
    return parser.parse_args()


def cxcywh_to_xywh(box, width: int, height: int) -> tuple[float, float, float, float]:
    cx, cy, box_width, box_height = box.tolist()
    x = (cx - box_width / 2.0) * width
    y = (cy - box_height / 2.0) * height
    return x, y, box_width * width, box_height * height


def sequence_names(split: Path, selected: Iterable[str] | None) -> list[str]:
    available = sorted(path.name for path in split.iterdir() if path.is_dir())
    if selected:
        missing = sorted(set(selected) - set(available))
        if missing:
            raise FileNotFoundError(f"sequences not found in {split}: {missing}")
        return [name for name in available if name in set(selected)]
    return available


def main() -> None:
    args = parse_args()
    official_root = args.official_root.resolve()
    config_path = args.config.resolve()
    checkpoint_path = args.checkpoint.resolve() if args.checkpoint is not None else None
    split = args.data_split.resolve()
    output_dir = args.output_dir.resolve()
    feature_output_dir = (
        args.feature_output_dir.resolve()
        if args.feature_output_dir is not None
        else None
    )
    sys.path.insert(0, str(official_root))
    os.chdir(official_root)

    import torch

    from data.seq_dataset import SeqDataset
    from models import build_model
    from structures.track_instances import TrackInstances
    from utils.nested_tensor import tensor_list_to_nested_tensor
    from utils.utils import yaml_to_dict

    config = yaml_to_dict(str(config_path))
    config.update(
        {
            "AVAILABLE_GPUS": None,
            "DEVICE": args.device,
            "USE_CHECKPOINT": False,
            "PRETRAINED_BACKBONE": False,
            "VISUALIZE": False,
        }
    )
    device = torch.device(args.device)
    model = build_model(config).eval()
    checkpoint_report = {"random_init": True}
    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location="cpu")
        state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
        if any(key.startswith("module.") for key in state_dict):
            state_dict = {
                key.removeprefix("module."): value for key, value in state_dict.items()
            }
        incompatible = model.load_state_dict(state_dict, strict=True)
        checkpoint_report = {
            "random_init": False,
            "path": str(checkpoint_path),
            "missing": list(incompatible.missing_keys),
            "unexpected": list(incompatible.unexpected_keys),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    if feature_output_dir is not None:
        feature_output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name in sequence_names(split, args.sequences):
        output_path = output_dir / f"{name}.txt"
        feature_path = (
            feature_output_dir / f"{name}.npz"
            if feature_output_dir is not None
            else None
        )
        products = [output_path] + ([feature_path] if feature_path is not None else [])
        existing = [path.exists() for path in products]
        if args.resume and all(existing):
            summary = {
                "sequence": name,
                "skipped": True,
                "output": str(output_path),
                "feature_output": str(feature_path) if feature_path else None,
            }
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            continue
        if any(existing):
            raise FileExistsError(
                f"refusing incomplete or non-resume export state for {name}: "
                f"{[(str(path), present) for path, present in zip(products, existing)]}"
            )
        dataset = SeqDataset(str(split / name))
        dataset.image_height = args.image_height
        dataset.image_width = args.image_width
        if len(dataset.image_paths) != len(dataset.event_paths):
            raise ValueError(
                f"{name}: APS/DVS count mismatch "
                f"({len(dataset.image_paths)} != {len(dataset.event_paths)})"
            )
        frame_count = len(dataset)
        kept_count = 0
        feature_parts = []
        query_index_parts = []
        frame_offsets = [0]
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            with torch.inference_mode():
                for item in range(frame_count):
                    (image, original), _, (event_image, _), _ = dataset[item]
                    frame = tensor_list_to_nested_tensor([image]).to(device)
                    event_frame = tensor_list_to_nested_tensor([event_image]).to(device)
                    tracks = [
                        TrackInstances(
                            hidden_dim=model.hidden_dim,
                            num_classes=model.num_classes,
                            use_dab=config["USE_DAB"],
                        ).to(device)
                    ]
                    output = model(frame=frame, event_frame=event_frame, tracks=tracks)
                    logits, boxes = output["pred_logits"], output["pred_bboxes"]
                    logits = logits[0, : model.n_det_queries].sigmoid()
                    boxes = boxes[0, : model.n_det_queries]
                    scores, labels = logits.max(dim=-1)
                    keep = scores >= args.score_threshold
                    if feature_output_dir is not None:
                        hidden = output["outputs"][0, : model.n_det_queries]
                        feature_parts.append(
                            hidden[keep].detach().cpu().to(torch.float16).numpy()
                        )
                        query_index_parts.append(
                            torch.arange(model.n_det_queries, device=keep.device)[keep]
                            .cpu()
                            .to(torch.int16)
                            .numpy()
                        )
                        frame_offsets.append(frame_offsets[-1] + int(keep.sum()))
                    height, width = original.shape[:2]
                    for query_box, score, label in zip(boxes[keep], scores[keep], labels[keep]):
                        class_id = FEMOT_CLASS_IDS[int(label)]
                        x, y, box_width, box_height = cxcywh_to_xywh(
                            query_box.cpu(), width, height
                        )
                        writer.writerow(
                            (
                                item + 1,
                                -1,
                                f"{x:.3f}",
                                f"{y:.3f}",
                                f"{box_width:.3f}",
                                f"{box_height:.3f}",
                                f"{float(score):.7f}",
                                class_id,
                            )
                        )
                        kept_count += 1
        if feature_output_dir is not None:
            hidden_dim = int(model.hidden_dim)
            np.savez(
                feature_path,
                features=(
                    np.concatenate(feature_parts).astype(np.float16, copy=False)
                    if feature_parts
                    else np.empty((0, hidden_dim), dtype=np.float16)
                ),
                frame_offsets=np.asarray(frame_offsets, dtype=np.int64),
                query_indices=(
                    np.concatenate(query_index_parts).astype(np.int16, copy=False)
                    if query_index_parts
                    else np.empty(0, dtype=np.int16)
                ),
                first_frame=np.asarray(1, dtype=np.int32),
            )
        summary = {
            "sequence": name,
            "frames": frame_count,
            "detections": kept_count,
            "output": str(output_path),
            "feature_output": str(feature_path) if feature_path else None,
        }
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    manifest = {
        "config": str(config_path),
        "checkpoint": checkpoint_report,
        "data_split": str(split),
        "layer": "final",
        "merge_layer": config["MERGE_DET_TRACK_LAYER"],
        "score_threshold": args.score_threshold,
        "image_size_limit": [args.image_height, args.image_width],
        "feature_output_dir": str(feature_output_dir) if feature_output_dir else None,
        "sequences": summaries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "sequences": len(summaries)}))


if __name__ == "__main__":
    main()

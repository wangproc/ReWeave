#!/usr/bin/env python3
"""Train the multimodal candidate-node expert used by ReWeave."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional

from reweave.observation import LATTICE_NODE_SCALAR_NAMES, LatticeNodeNetwork


ARRAY_KEYS = ("queries", "aps", "dvs", "scalars", "labels", "target_iou", "target_delta")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--negative-ratio", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=20260908)
    return parser.parse_args()


def load_one(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        values = {key: data[key] for key in ARRAY_KEYS + ("scalar_names", "dimensions")}
    if tuple(values["scalar_names"].tolist()) != LATTICE_NODE_SCALAR_NAMES:
        raise ValueError(f"node schema mismatch: {path}")
    return values


def concatenate(paths: list[Path]) -> dict[str, np.ndarray]:
    parts = [load_one(path) for path in paths]
    if any(not np.array_equal(parts[0]["dimensions"], item["dimensions"]) for item in parts[1:]):
        raise ValueError("node feature dimensions differ")
    return {
        **{key: np.concatenate([item[key] for item in parts]) for key in ARRAY_KEYS},
        "dimensions": parts[0]["dimensions"],
    }


def forward(model, data, indices, mean, scale, device):
    return model(
        torch.from_numpy(data["queries"][indices].astype(np.float32)).to(device),
        torch.from_numpy(data["aps"][indices].astype(np.float32)).to(device),
        torch.from_numpy(data["dvs"][indices].astype(np.float32)).to(device),
        torch.from_numpy((data["scalars"][indices] - mean) / scale).to(device),
    )


def predict(model, data, mean, scale, device, batch_size):
    probabilities, qualities = [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(data["labels"]), batch_size):
            indices = slice(start, min(start + batch_size, len(data["labels"])))
            logits, quality, _ = forward(model, data, indices, mean, scale, device)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            qualities.append(quality.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(qualities)


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    train = concatenate(args.train_dataset)
    validation = load_one(args.validation_dataset)
    if not np.array_equal(train["dimensions"], validation["dimensions"]):
        raise ValueError("training and validation dimensions differ")
    mean = train["scalars"].mean(axis=0).astype(np.float32)
    scale = train["scalars"].std(axis=0).astype(np.float32)
    scale[scale < 1.0e-4] = 1.0
    dimensions = tuple(int(value) for value in train["dimensions"])
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = LatticeNodeNetwork.build(*dimensions, train["scalars"].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1.0e-4)
    positive = np.flatnonzero(train["labels"] > 0)
    negative = np.flatnonzero(train["labels"] <= 0)
    sampled_positive_prior = 1.0 / (1.0 + args.negative_ratio)
    true_positive_prior = float(np.mean(train["labels"] > 0))
    prior_logit_shift = float(
        np.log(true_positive_prior / (1.0 - true_positive_prior))
        - np.log(sampled_positive_prior / (1.0 - sampled_positive_prior))
    )
    best_auc, best_state = -1.0, None
    hard_negative = None
    for epoch in range(args.epochs):
        desired_negative = min(len(negative), len(positive) * args.negative_ratio)
        if hard_negative is not None:
            hard_count = min(len(hard_negative), desired_negative // 2)
            random_count = desired_negative - hard_count
            sampled_negative = np.concatenate(
                (hard_negative[:hard_count], rng.choice(negative, random_count, replace=False))
            )
        else:
            sampled_negative = rng.choice(negative, desired_negative, replace=False)
        indices = np.concatenate((positive, sampled_negative))
        rng.shuffle(indices)
        model.train()
        losses = []
        for start in range(0, len(indices), args.batch_size):
            batch = indices[start : start + args.batch_size]
            logits, quality, delta = forward(model, train, batch, mean, scale, device)
            target = torch.from_numpy(train["labels"][batch].astype(np.float32)).to(device)
            target_iou = torch.from_numpy(train["target_iou"][batch]).to(device)
            target_delta = torch.from_numpy(train["target_delta"][batch]).to(device)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target)
            loss = loss + 0.20 * functional.smooth_l1_loss(quality, target_iou)
            if torch.any(target > 0):
                loss = loss + 0.20 * functional.smooth_l1_loss(delta[target > 0], target_delta[target > 0])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        probability, quality = predict(model, validation, mean, scale, device, args.batch_size * 2)
        auc = float(roc_auc_score(validation["labels"], probability))
        ap = float(average_precision_score(validation["labels"], probability))
        print(json.dumps({"epoch": epoch + 1, "loss": float(np.mean(losses)), "validation_auc": auc, "validation_ap": ap}), flush=True)
        if auc > best_auc:
            best_auc = auc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            train_probability, _ = predict(model, train, mean, scale, device, args.batch_size * 2)
            hard_negative = negative[np.argsort(-train_probability[negative])]
    if best_state is None:
        raise RuntimeError("no lattice-node checkpoint selected")
    model.load_state_dict(best_state)
    probability, quality = predict(model, validation, mean, scale, device, args.batch_size * 2)
    artifact = {
        "format_version": 1,
        "scalar_names": LATTICE_NODE_SCALAR_NAMES,
        "scalar_mean": mean,
        "scalar_scale": scale,
        "dimensions": dimensions,
        "training_positive_rate": true_positive_prior,
        "sampled_positive_prior": sampled_positive_prior,
        "prior_logit_shift": prior_logit_shift,
        "state_dict": best_state,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    print(f"Saved observation calibration: {args.output}")


if __name__ == "__main__":
    main()

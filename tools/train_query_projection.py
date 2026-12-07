#!/usr/bin/env python3
"""Train a balanced FEMOT identity projection over frozen APS/DVS ROI features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reweave.query_projection import AppearanceProjectionNetwork


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--samples-per-identity", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260827)
    return parser.parse_args()


def load(path: Path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    train = load(args.train_dataset)
    validation = load(args.validation_dataset)
    if train["features"].shape[1] != validation["features"].shape[1]:
        raise ValueError("training and validation feature dimensions differ")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    identities = len(train["identity_keys"])
    model = AppearanceProjectionNetwork.build(
        train["features"].shape[1], args.embedding_dim, identities
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.0e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    by_identity = [np.flatnonzero(train["labels"] == identity) for identity in range(identities)]
    best_loss = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        selected = np.concatenate(
            [
                rng.choice(
                    indices,
                    size=min(len(indices), args.samples_per_identity),
                    replace=False,
                )
                for indices in by_identity
            ]
        )
        rng.shuffle(selected)
        model.train()
        losses = []
        for start in range(0, len(selected), args.batch_size):
            indices = selected[start : start + args.batch_size]
            features = torch.from_numpy(train["features"][indices].astype(np.float32)).to(device)
            labels = torch.from_numpy(train["labels"][indices].astype(np.int64)).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(features)
            loss = criterion(logits * 16.0, labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        epoch_loss = float(np.mean(losses))
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(json.dumps({"epoch": epoch + 1, "loss": epoch_loss}), flush=True)
    model.load_state_dict(best_state)
    artifact = {
        "format_version": 1,
        "input_dim": train["features"].shape[1],
        "embedding_dim": args.embedding_dim,
        "state_dict": {
            key: value for key, value in best_state.items()
            if not key.startswith("classifier.")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    print(f"Saved query projection: {args.output}")


if __name__ == "__main__":
    main()

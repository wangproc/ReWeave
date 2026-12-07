#!/usr/bin/env python3
"""Run HOTA, CLEAR and Identity metrics on a prepared FEMOT layout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trackeval-root", type=Path, required=True)
    parser.add_argument("--layout-root", type=Path, required=True)
    parser.add_argument("--parallel-cores", type=int, default=1)
    args = parser.parse_args()

    import numpy as np

    # TrackEval still references aliases removed by recent NumPy releases.
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    sys.path.insert(0, str(args.trackeval_root.resolve()))
    import trackeval

    layout = args.layout_root.resolve()
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(
        {
            "USE_PARALLEL": args.parallel_cores > 1,
            "NUM_PARALLEL_CORES": args.parallel_cores,
            "BREAK_ON_ERROR": True,
            "PRINT_RESULTS": True,
            "PRINT_ONLY_COMBINED": True,
            "OUTPUT_SUMMARY": True,
            "OUTPUT_DETAILED": False,
            "PLOT_CURVES": False,
        }
    )
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        {
            "GT_FOLDER": str(layout / "gt"),
            "TRACKERS_FOLDER": str(layout / "trackers"),
            "OUTPUT_FOLDER": str(layout / "results"),
            "TRACKERS_TO_EVAL": ["ReWeave"],
            "BENCHMARK": "FEMOT",
            "SPLIT_TO_EVAL": "test-combined",
            "CLASSES_TO_EVAL": ["pedestrian"],
            "DO_PREPROC": False,
            "PRINT_CONFIG": False,
        }
    )
    metrics_config = {"METRICS": ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5}
    metrics = [
        trackeval.metrics.HOTA(metrics_config),
        trackeval.metrics.CLEAR(metrics_config),
        trackeval.metrics.Identity(metrics_config),
    ]
    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    evaluator.evaluate([dataset], metrics)


if __name__ == "__main__":
    main()

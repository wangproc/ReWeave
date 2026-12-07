"""Run the complete ReWeave tracking pipeline."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import json
from pathlib import Path
from reweave.pipeline import run

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path('data/femot'))
    p.add_argument('--checkpoints', type=Path, default=Path('checkpoints'))
    p.add_argument('--output', type=Path, default=Path('outputs/femot'))
    p.add_argument('--events-dir', type=Path, help='Root of frame-aligned event slices for regenerating support')
    args = p.parse_args()
    run(args.inputs, args.checkpoints, args.output,
        json.loads((Path(__file__).resolve().parent/'configs/femot.json').read_text()), events=args.events_dir)

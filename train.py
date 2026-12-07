"""Train the FEMOT MCIM and EIR association models."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
from pathlib import Path
import argparse
from reweave.training import train

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=Path('data/femot'))
    p.add_argument('--dataset-root', type=Path, default=Path('datasets/FEMOT'))
    p.add_argument('--output', type=Path, default=Path('checkpoints'))
    p.add_argument('--config-root', type=Path, default=Path('configs'))
    p.add_argument('--stage', choices=('mcim', 'eir', 'all'), default='all',
                   help='Training stage; the complete tracker uses both trained models')
    args = p.parse_args()
    train(args.inputs, args.dataset_root, args.output, args.config_root, stage=args.stage)

"""Evaluate ReWeave predictions with the FEMOT combined-class protocol."""
from pathlib import Path
import argparse
import subprocess
import sys
import json

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--predictions', type=Path, default=Path('outputs/femot'))
    p.add_argument('--trackeval-root', type=Path, default=Path('third_party/TrackEval'))
    p.add_argument('--output', type=Path, default=Path('outputs/evaluation'))
    args = p.parse_args()
    subprocess.run([sys.executable, 'tools/prepare_evaluation.py', '--dataset-split', str(args.dataset_root/'test'),
                    '--predictions', str(args.predictions), '--output-root', str(args.output),
                    ], check=True)
    subprocess.run([sys.executable, 'tools/run_evaluation.py', '--trackeval-root', str(args.trackeval_root),
                    '--layout-root', str(args.output)], check=True)
    summary = next((args.output/'results').rglob('*_summary.txt')).read_text().splitlines()
    metrics = dict(zip(summary[0].split(), map(float, summary[1].split())))
    (args.output/'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

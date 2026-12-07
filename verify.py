"""Verify release files and optionally compare complete FEMOT predictions."""
from pathlib import Path
import argparse
import hashlib
import json

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', type=Path)
    p.add_argument('--inputs', type=Path, help='Verify the downloaded FEMOT prepared inputs')
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root/'manifest.json').read_text())
    for name, record in manifest['files'].items():
        path = root/name
        if not path.is_file():
            raise FileNotFoundError(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'Checksum mismatch: {name}')
    print(f"Verified {len(manifest['files'])} release files.")
    if args.inputs is not None:
        inputs = json.loads((root/'prepared_inputs_manifest.json').read_text())
        for name, record in inputs['files'].items():
            path = args.inputs/name
            if not path.is_file():
                raise FileNotFoundError(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError(f'Input checksum mismatch: {name}')
        print(f"Verified {len(inputs['files'])} prepared input files.")
    if args.predictions is not None:
        names = (root/'configs/test20.txt').read_text().splitlines()
        for name in names:
            reference = root/'results/femot'/(name+'.txt')
            actual = args.predictions/(name+'.txt')
            if reference.read_bytes() != actual.read_bytes():
                raise ValueError(f'Prediction differs: {name}')
        print(f'All {len(names)} sequences exactly match the reference predictions.')

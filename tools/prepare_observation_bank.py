"""Create a GT-free FEMOT observation bank from detector and regional features."""
from pathlib import Path
import argparse
import configparser
import json
import numpy as np
import torch
from reweave.features import QueryFeatureProvider
from reweave.mot_io import read_mot_detections
from reweave.observation import LatticeNodeRanker, lattice_node_scalars
from reweave.query_projection import AppearanceProjectionNetwork


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-split', type=Path, required=True)
    p.add_argument('--detections', type=Path, required=True)
    p.add_argument('--query-features', type=Path, required=True)
    p.add_argument('--roi-features', type=Path, required=True)
    p.add_argument('--sequences-file', type=Path, required=True)
    p.add_argument('--checkpoints', type=Path, default=Path('checkpoints'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ranker = LatticeNodeRanker.load(args.checkpoints/'observation_calibration.pt')
    projection = torch.load(args.checkpoints/'query_projection.pt', map_location='cpu')
    model = AppearanceProjectionNetwork.build(int(projection['input_dim']), int(projection['embedding_dim']), None).eval().to(args.device)
    model.load_state_dict(projection['state_dict'])
    metadata = {}
    for name in args.sequences_file.read_text().splitlines():
        name = name.strip()
        if not name:
            continue
        ini = configparser.ConfigParser()
        ini.read(args.dataset_split/name/'seqinfo.ini')
        info = {k: ini.getint('Sequence', k) for k in ['seqLength', 'imWidth', 'imHeight']}
        metadata[name] = info
        detections = read_mot_detections(args.detections/(name+'.txt'))
        query = QueryFeatureProvider(args.query_features/(name+'.npz'))
        roi = QueryFeatureProvider(args.roi_features/(name+'.npz'))
        arrays = {k: [] for k in ['queries', 'aps', 'dvs', 'scalars', 'frames', 'boxes', 'classes', 'detector_score']}
        for frame, dets in sorted(detections.items()):
            for i, d in enumerate(dets):
                q = query.get(frame, d.source_index); r = roi.get(frame, d.source_index)
                qi = query.get_query_index(frame, d.source_index)
                if q is None or r is None or qi is None:
                    raise ValueError(f'Missing feature: {name}/{frame}/{d.source_index}')
                arrays['queries'].append(q); arrays['aps'].append(r[:128]); arrays['dvs'].append(r[128:])
                arrays['scalars'].append(lattice_node_scalars(dets, i, qi, frame, info['seqLength'], info['imWidth'], info['imHeight']))
                arrays['frames'].append(frame); arrays['boxes'].append(d.box)
                arrays['classes'].append(d.class_id); arrays['detector_score'].append(d.score)
        x = {k: np.asarray(v) for k, v in arrays.items()}
        probability, quality, _ = ranker.predict(*(x[k] for k in ['queries', 'aps', 'dvs', 'scalars']), device=args.device)
        keep = probability >= .001
        embedding = []
        with torch.inference_mode():
            for chunk in np.array_split(np.flatnonzero(keep), max(1, (int(keep.sum())+8191)//8192)):
                embedding.append(model.embed(torch.from_numpy(x['queries'][chunk].astype(np.float32)).to(args.device)).cpu().numpy().astype(np.float16))
        np.savez_compressed(args.output/(name+'.npz'),
                            frames=x['frames'][keep].astype(np.int32), boxes=x['boxes'][keep].astype(np.float32),
                            classes=x['classes'][keep].astype(np.int8), probability=probability[keep].astype(np.float32),
                            quality=quality[keep].astype(np.float32), detector_score=x['detector_score'][keep].astype(np.float32),
                            embedding=np.concatenate(embedding), aps=x['aps'][keep].astype(np.float16), dvs=x['dvs'][keep].astype(np.float16))
        print(name, int(keep.sum()), flush=True)
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()

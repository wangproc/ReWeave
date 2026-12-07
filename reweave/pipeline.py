"""ReWeave inference: MCIM, quality/linking, event-supported reassociation."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import torch
import joblib
from scipy.optimize import linear_sum_assignment
from .association import AssociationConfig, MemoryAssociation
from .memory import IdentityMemory
from .types import Detection
from .matching import iou_matrix
from .mot_io import write_mot_tracks
from .io import MotRow, write_rows
from . import graph, tracklets
from .assignment import solve, native_edges


def load_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def nms(ids, boxes, classes, probability):
    selected = []
    for i in sorted(ids, key=lambda x: -probability[x]):
        peers = [j for j in selected if classes[j] == classes[i]]
        if peers and np.max(iou_matrix(boxes[i][None], boxes[peers])) > .7:
            continue
        selected.append(i)
    return sorted(selected)


def initial_tracks(data, length, relation, config):
    tracker = MemoryAssociation(relation, config)
    outputs = []
    for f in range(1, length+1):
        ids = np.flatnonzero((data['frames'] == f) & (data['probability'] >= .1))
        ids = nms(ids, data['boxes'], data['classes'], data['probability'])
        dets = [Detection(data['boxes'][i], float(data['probability'][i]),
                          int(data['classes'][i]), int(i), data['embedding'][i]) for i in ids]
        roi = {int(i): np.r_[data['aps'][i], data['dvs'][i]].astype(np.float32) for i in ids}
        outputs.extend(tracker.update(f, dets, roi))
    return outputs


def consolidate(path, bank, model, config):
    segments = tracklets.extract(path, bank)
    if not segments:
        return []
    quality = model['quality'].predict(np.stack([s['stats'] for s in segments]))
    keep = quality >= config['quality_threshold']
    pairs, x = tracklets.edges(segments, config['coarse_max_gap'])
    n = len(segments)
    cost = np.zeros((n, n*2))
    cost[:, :n] = 1e6
    if len(x):
        probability = model['link'].predict_proba(x)[:, 1]
        for (i, j), p in zip(pairs, probability):
            if keep[i] and keep[j]:
                cost[i, j] = config['coarse_link_threshold']-p
    ri, ci = linear_sum_assignment(cost)
    parent = {int(j): int(i) for i, j in zip(ri, ci) if j < n and cost[i, j] < 0}

    def root(i):
        while i in parent:
            i = parent[i]
        return i

    return [replace(r, object_id=segments[root(i)]['identity'])
            for i, s in enumerate(segments) if keep[i] for r in s['rows']]


def build_graph(path, bank, config):
    segments, _ = graph.extract(path, bank, config['tracklet_length'])
    pairs, features = graph.edges(segments, config['max_gap'])
    rows = [[i, r.frame_id, r.object_id, *r.box, r.score, r.class_id]
            for i, s in enumerate(segments) for r in s['rows']]
    return {'pairs': pairs, 'features': features, 'rows': np.asarray(rows, dtype=float).reshape(-1, 9),
            'start': np.array([s['start'] for s in segments]),
            'end': np.array([s['end'] for s in segments]),
            'parent': np.array([s['parent'] for s in segments]),
            'classes': np.array([s['class'] for s in segments])}


def revise(data, model, threshold):
    if not len(data['start']):
        return []
    x = np.c_[data['features'][:, :24], data['event']]
    probability = np.clip(model.predict_proba(x)[:, 1], 1e-6, 1-1e-6) if len(x) else np.empty(0)
    benefit = np.log(probability/(1-probability))-np.log(threshold/(1-threshold))
    native = native_edges(data['parent'], data['start'], data['end'])
    native_set = set(map(tuple, native))
    pairs = data['pairs']
    native_mask = np.array([tuple(p) in native_set for p in pairs], dtype=bool)
    benefit[native_mask] = np.maximum(benefit[native_mask], 1.)
    benefit[(data['features'][:, -1] > 0) & ~native_mask] = -1
    existing = set(map(tuple, pairs))
    missing = np.asarray([p for p in native if tuple(p) not in existing], dtype=np.int64).reshape(-1, 2)
    if len(missing):
        pairs = np.concatenate([pairs, missing])
        benefit = np.r_[benefit, np.full(len(missing), 1e-3)]
    labels, links = solve(len(data['start']), pairs, benefit)
    rows = [MotRow(int(r[1]), int(labels[int(r[0])]), r[3:7], float(r[7]), int(r[8]), int(r[0]))
            for r in data['rows']]
    if len({(r.frame_id, r.object_id) for r in rows}) != len(rows):
        raise ValueError('Duplicate identity in one frame')
    return rows


def run(inputs, checkpoints, output, config, events=None):
    subset = 'test20'
    inputs, checkpoints, output = map(Path, (inputs, checkpoints, output))
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    relation = IdentityMemory(checkpoints/'mcim.pt')
    quality = joblib.load(checkpoints/'track_quality.joblib')
    eir = joblib.load(checkpoints/'eir.joblib')['model']
    metadata = json.loads((inputs/'metadata.json').read_text())[subset]
    expected = 20
    if len(metadata) != expected:
        raise ValueError('Incomplete sequence manifest')
    working = output/'intermediate'
    working.mkdir()
    for name in sorted(metadata):
        bank = inputs/'bank'/subset
        data = load_npz(bank/(name+'.npz'))
        online = working/(name+'_online.txt')
        coarse = working/(name+'.txt')
        write_mot_tracks(online, initial_tracks(data, metadata[name]['seqLength'], relation,
                                             AssociationConfig(**config['association'])))
        # The bank identifier is the sequence name, including for intermediate files.
        canonical = working/(name+'.txt')
        online.replace(canonical)
        rows = consolidate(canonical, bank, quality, config)
        write_rows(coarse, rows)
        g = build_graph(coarse, bank, config)
        support_path = inputs/'event_support'/subset/(name+'.npz')
        cached = load_npz(support_path) if support_path.exists() else {}
        same = all(k in cached and g[k].shape == cached[k].shape and
                   np.allclose(g[k], cached[k], rtol=0, atol=1e-7)
                   for k in ['pairs', 'features', 'rows', 'start', 'end', 'parent', 'classes'])
        if same:
            g['event'] = cached['event']
        else:
            if events is None:
                raise ValueError(f'{name}: regenerate event support for these tracklets with --events-dir')
            from .prepare import event_support
            g['event'] = event_support(g, Path(events)/name, metadata[name])
        result = output/(name+'.txt')
        write_rows(result, revise(g, eir, config['link_threshold']))
        print(name, len(rows), flush=True)
    return output

"""Train the FEMOT MCIM identity scorer and EIR connection scorer."""
from pathlib import Path
from collections import Counter
import json
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, mean_absolute_error
from .memory import RelationNet, pair_features
from .pipeline import load_npz
from .io import MotRow, read_rows, match_rows
from .matching import iou_matrix, gated_assignment
from .tracklets import extract, edges


def make_pairs(data, sequence_ids, seed, limit):
    rng = np.random.default_rng(seed)
    features, labels, frames, sequences = (data[k] for k in ('features', 'labels', 'frames', 'sequences'))
    groups = {int(k): np.flatnonzero(labels == k)
              for k in np.unique(labels[np.isin(sequences, sequence_ids)])}
    pool = {s: np.flatnonzero(sequences == s) for s in sequence_ids}
    memories, candidates, targets = [], [], []
    anchors = rng.permutation(np.flatnonzero(np.isin(sequences, sequence_ids)))[:limit]
    for anchor in anchors:
        own = groups[int(labels[anchor])]
        previous = own[(frames[own] < frames[anchor]) & (frames[own] >= frames[anchor]-30)]
        if not len(previous):
            continue
        previous = previous[np.argsort(frames[previous])][-4:]
        nearby = pool[int(sequences[anchor])]
        nearby = nearby[(np.abs(frames[nearby]-frames[anchor]) <= 2) & (labels[nearby] != labels[anchor])]
        if not len(nearby):
            continue
        negative = int(rng.choice(nearby))
        memory = features[previous].astype(np.float32).mean(axis=0)
        other = pool[int(sequences[anchor])]
        other = other[(frames[other] < frames[anchor]) & (frames[other] >= frames[anchor]-30)
                      & (labels[other] != labels[anchor])]
        if len(other) and rng.random() < .1:
            memory = .85*memory+.15*features[rng.choice(other)]
        memories.extend([memory, memory])
        candidates.extend([features[anchor], features[negative]])
        targets.extend([1, 0])
    if not targets:
        raise ValueError('No valid identity pairs')
    return np.asarray(memories), np.asarray(candidates), np.asarray(targets, np.float32)


def train_mcim(inputs, output, splits):
    source = inputs/'training_observations.npz'
    data = load_npz(source)
    names = [r['sequence'] for r in json.loads(source.with_suffix('.json').read_text())['sequences']]
    train = make_pairs(data, [names.index(n) for n in splits['train19']], 101, 40000)
    dev = make_pairs(data, [names.index(n) for n in splits['holdout6']], 202, 16000)
    torch.manual_seed(303)
    net = RelationNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    x = torch.from_numpy(pair_features(train[0], train[1])); y = torch.from_numpy(train[2])
    vx = torch.from_numpy(pair_features(dev[0], dev[1]))
    best = -1
    for epoch in range(12):
        net.train(); order = torch.randperm(len(x)); losses = []
        for ids in order.split(512):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[ids]), y[ids])
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        net.eval()
        with torch.inference_mode():
            pred = torch.cat([torch.sigmoid(net(v)) for v in vx.split(2048)]).numpy()
        metrics = {'epoch': epoch+1, 'loss': float(np.mean(losses)),
                   'auc': float(roc_auc_score(dev[2], pred)),
                   'ap': float(average_precision_score(dev[2], pred))}
        if metrics['auc'] > best:
            best = metrics['auc']
            torch.save({'state_dict': net.state_dict(), 'modality': 'aps_dvs',
                        'train_names': splits['train19'], 'dev_names': splits['holdout6'],
                        'test_identity_training': False}, output/'mcim.pt')
        print('MCIM', metrics, flush=True)


def train_quality(inputs, dataset, output, splits):
    datasets = {}
    for subset in ['train19', 'holdout6']:
        xs, ys, lx, ly = [], [], [], []
        for name in splits[subset]:
            path = inputs/'training_tracks'/subset/(name+'.txt')
            segments = extract(path, inputs/'bank'/subset)
            gt = read_rows(dataset/'train'/name/'gt/gt.txt', True)
            predictions = read_rows(path)
            matched = {}
            for frame, rows in predictions.items():
                truth = gt.get(frame, [])
                if not truth:
                    continue
                cost = 1-iou_matrix(np.stack([r.box for r in rows]), np.stack([r.box for r in truth]))
                cost[np.array([r.class_id for r in rows])[:, None] != np.array([r.class_id for r in truth])[None]] = 1e6
                matches, _, _ = gated_assignment(cost, .5)
                for i, j in matches:
                    matched[(frame, rows[i].object_id)] = truth[j].object_id
            identities = []
            for s in segments:
                labels = [matched.get((r.frame_id, r.object_id), -1) for r in s['rows']]
                valid = [v for v in labels if v >= 0]
                counts = Counter(valid)
                best, count = counts.most_common(1)[0] if counts else (-1, 0)
                identities.append(best if count/len(labels) >= .7 else -1)
                xs.append(s['stats']); ys.append(len(valid)/len(labels))
            pairs, features = edges(segments)
            if pairs:
                lx.append(features)
                ly.extend(int(identities[i] >= 0 and identities[i] == identities[j]) for i, j in pairs)
        datasets[subset] = np.array(xs), np.array(ys), np.concatenate(lx), np.array(ly)
    tx, ty, ex, ey = datasets['train19']; vx, vy, dx, dy = datasets['holdout6']
    quality = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
                                          l2_regularization=2, early_stopping=False)
    quality.fit(tx, ty)
    link = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=15, min_samples_leaf=30,
                                         l2_regularization=2, early_stopping=False)
    link.fit(ex, ey)
    joblib.dump({'quality': quality, 'link': link, 'test_labels_used': False}, output/'track_quality.joblib')
    p = link.predict_proba(dx)[:, 1]
    return {'quality_mae': float(mean_absolute_error(vy, quality.predict(vx))),
            'link_auc': float(roc_auc_score(dy, p)), 'link_ap': float(average_precision_score(dy, p))}


def train_eir(inputs, dataset, output, splits):
    datasets = {}
    for subset in ['train19', 'holdout6']:
        xs, ys, weights = [], [], []
        for name in splits[subset]:
            d = load_npz(inputs/'event_support'/subset/(name+'.npz'))
            gt = read_rows(dataset/'train'/name/'gt/gt.txt', True)
            rows = d['rows']; identity = np.full(len(rows), -1, np.int32)
            for frame in np.unique(rows[:, 1]):
                indices = np.flatnonzero(rows[:, 1] == frame)
                candidates = [MotRow(int(frame), int(rows[i, 2]), rows[i, 3:7], float(rows[i, 7]), int(rows[i, 8]), i) for i in indices]
                matches, _, _ = match_rows(gt.get(int(frame), []), candidates, .5, True)
                for g, j, _ in matches:
                    identity[indices[j]] = gt[int(frame)][g].object_id
            majority = []
            for s in range(len(d['start'])):
                ids = identity[rows[:, 0] == s]
                counts = Counter(ids[ids >= 0].tolist())
                label, count = counts.most_common(1)[0] if counts else (-1, 0)
                majority.append(label if count/max(int((ids >= 0).sum()), 1) >= .6 else -1)
            majority = np.array(majority); pairs = d['pairs']
            y = ((majority[pairs[:, 0]] >= 0) & (majority[pairs[:, 0]] == majority[pairs[:, 1]])).astype(np.int8)
            valid = (majority[pairs] >= 0).all(1)
            outgoing, incoming = {}, {}
            for e, (i, j) in enumerate(pairs):
                if valid[e]:
                    outgoing.setdefault((int(i), int(d['start'][j])), []).append(e)
                    incoming.setdefault((int(d['end'][i]), int(j)), []).append(e)
            hard = np.zeros(len(pairs), bool)
            for groups in [outgoing, incoming]:
                for ids in groups.values():
                    if y[ids].min() != y[ids].max():
                        hard[ids] = True
            xs.append(np.c_[d['features'][:, :24], d['event']][valid])
            ys.append(y[valid]); weights.append((1.+3*hard)[valid])
        datasets[subset] = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    tx, ty, tw = datasets['train19']; vx, vy, _ = datasets['holdout6']
    ids = np.random.default_rng(313).choice(len(ty), min(len(ty), 500000), replace=False)
    model = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=31, min_samples_leaf=60,
                                          learning_rate=.08, l2_regularization=2, early_stopping=False, random_state=313)
    model.fit(tx[ids], ty[ids], sample_weight=tw[ids]/tw[ids].mean())
    joblib.dump({'model': model, 'modality': 'event', 'test_identity_training': False}, output/'eir.joblib')
    p = model.predict_proba(vx)[:, 1]
    return {'auc': float(roc_auc_score(vy, p)), 'ap': float(average_precision_score(vy, p))}


def train(inputs, dataset, output, config_root, stage='all'):
    inputs, dataset, output, config_root = map(Path, (inputs, dataset, output, config_root))
    splits = {k: [n.strip() for n in (config_root/f).read_text().splitlines() if n.strip()]
              for k, f in [('train19', 'train19.txt'), ('holdout6', 'validation6.txt'), ('test20', 'test20.txt')]}
    assert not set(splits['train19']) & set(splits['holdout6'])
    assert not set(splits['train19']+splits['holdout6']) & set(splits['test20'])
    if stage not in ('mcim', 'eir', 'all'):
        raise ValueError(f'Unknown training stage: {stage}')
    stages = ('mcim', 'eir') if stage == 'all' else (stage,)
    targets = {'mcim': output/'mcim.pt', 'eir': output/'eir.joblib'}
    for name in stages:
        if targets[name].exists():
            raise FileExistsError(f'Trained checkpoint already exists: {targets[name]}')
    if 'mcim' in stages:
        for path in [inputs/'training_observations.npz', inputs/'training_observations.json']:
            if not path.is_file():
                raise FileNotFoundError(path)
    if 'eir' in stages:
        for subset in ['train19', 'holdout6']:
            for name in splits[subset]:
                for path in [dataset/'train'/name/'gt/gt.txt',
                             inputs/'event_support'/subset/(name+'.npz')]:
                    if not path.is_file():
                        raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if 'mcim' in stages:
        train_mcim(inputs, output, splits)
        print(f'Saved MCIM: {targets["mcim"]}', flush=True)
    if 'eir' in stages:
        metrics = train_eir(inputs, dataset, output, splits)
        print('EIR', metrics, flush=True)
        print(f'Saved EIR: {targets["eir"]}', flush=True)

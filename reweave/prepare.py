"""Compute event-derived support from frame-aligned raw event slices."""
from pathlib import Path
import numpy as np
from .event_io import DirectoryEventProvider
from .event_transport import DenseEventTransport, owned_seeds
from .event_support import propagate, endpoint, competition_features


def support_from_fields(data, fields, confidence, width, height, spacing=4):
    pairs, rows = data['pairs'], data['rows']
    scene = {}
    first, last = [], []
    for r in rows:
        scene.setdefault(int(r[1]), {})[int(r[2])] = r[3:7]
    for i in range(len(data['start'])):
        r = rows[rows[:, 0] == i]
        first.append(r[0, 3:7]); last.append(r[-1, 3:7])
    first, last = np.asarray(first), np.asarray(last)
    seeds = {}

    def seed(frame, identity):
        if frame not in seeds:
            seeds[frame] = owned_seeds(scene[frame], width, height)
        return seeds[frame].get(identity, np.empty((0, 2), np.float32))

    forward = np.zeros((len(pairs), 6), np.float32)
    backward = np.zeros_like(forward)
    sources, targets = {}, {}
    for e, (i, j) in enumerate(pairs):
        sources.setdefault(int(i), []).append(e)
        targets.setdefault(int(j), []).append(e)
    for i, ids in sources.items():
        start = int(data['end'][i])
        points = seed(start, int(data['parent'][i]))
        stop = int(max(data['start'][pairs[ids, 1]]))
        states = propagate(fields, confidence, points, start, stop, spacing)
        for e in ids:
            j = pairs[e, 1]
            forward[e] = endpoint(states[int(data['start'][j])], points, last[i], first[j])
    for j, ids in targets.items():
        start = int(data['start'][j])
        points = seed(start, int(data['parent'][j]))
        stop = int(min(data['end'][pairs[ids, 0]]))
        states = propagate(fields, confidence, points, start, stop, spacing)
        for e in ids:
            i = pairs[e, 0]
            backward[e] = endpoint(states[int(data['end'][i])], points, first[j], last[i])
    return competition_features(forward, backward, pairs, data['start'], data['end'])


def event_support(data, event_dir, info):
    width, height, length = (info[k] for k in ['imWidth', 'imHeight', 'seqLength'])
    engine = DenseEventTransport(width, height)
    provider = DirectoryEventProvider(Path(event_dir))
    shape = ((height+3)//4, (width+3)//4)
    fields = np.zeros((length+1, *shape, 2), np.float16)
    confidence = np.zeros((length+1, *shape), np.float16)
    for frame in range(1, length+1):
        event = provider.get(frame)
        if event is None and frame > 1:
            raise FileNotFoundError(f'Missing event interval: {event_dir}/{frame:06d}.npz')
        flow, q = engine.update(event)
        fields[frame], confidence[frame] = flow[::2, ::2], q[::2, ::2]
    return support_from_fields(data, fields.astype(np.float32), confidence.astype(np.float32), width, height)

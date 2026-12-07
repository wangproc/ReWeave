"""Forward and inverse queries of the same event-derived displacement field."""
import numpy as np
from .event_transport import sample

def propagate(fields, confidence, points, start, stop, spacing=4):
    positions = np.asarray(points, np.float32).copy()
    weights = np.ones(len(positions), np.float32)
    result = {start: (positions.copy(), weights.copy())}
    direction = 1 if stop >= start else -1
    for current in range(start, stop, direction):
        f = current + 1 if direction == 1 else current
        if not len(positions):
            result[current + direction] = (positions.copy(), weights.copy())
            continue
        if direction == 1:
            step = sample(fields[f], positions, spacing)
            q = sample(confidence[f], positions, spacing)[:, 0]
            positions += step
        else:
            destination = positions.copy()
            origin = destination.copy()
            for _ in range(5):
                origin = destination - sample(fields[f], origin, spacing)
            residual = np.linalg.norm(origin + sample(fields[f], origin, spacing) - destination, axis=1)
            q = sample(confidence[f], origin, spacing)[:, 0] * np.exp(-residual / max(spacing, 1))
            q[residual > 2 * spacing] = 0
            positions = origin
        weights = np.minimum(weights, q)
        result[current + direction] = (positions.copy(), weights.copy())
    return result

def endpoint(state, initial, source_box, destination_box):
    """Support fractions and origin-aware center agreement (six scalars)."""
    (points, w) = state
    initial = np.asarray(initial)
    a = np.asarray(source_box)
    b = np.asarray(destination_box)
    if not len(points):
        return np.zeros(6, np.float32)
    good = w > 0.15
    inside = ((points >= b[:2]) & (points <= b[2:])).all(1)
    support = float(np.sum(w * inside) / max(w.sum(), 1e-08))
    shift = np.median(points[good] - initial[good], axis=0) if good.any() else np.zeros(2)
    center = (a[:2] + a[2:]) / 2 + shift
    target = (b[:2] + b[2:]) / 2
    error = np.linalg.norm(center - target) / max(np.linalg.norm(a[2:] - a[:2]), 1)
    agreement = float(np.exp(-error)) if good.any() else 0.0
    return np.array([good.mean(), w.mean(), support, (inside & good).mean(), agreement, float(good.sum() >= 3)], np.float32)

def competition_features(forward, backward, pairs, start, end):
    """Six directional supports each plus four joint/exclusive scores = 16."""
    result = np.c_[forward, backward, np.zeros((len(pairs), 4), np.float32)].astype(np.float32)
    f = forward[:, 2] * forward[:, 0]
    b = backward[:, 2] * backward[:, 0]
    result[:, 12] = np.sqrt(f * b)
    result[:, 13] = np.minimum(forward[:, 5], backward[:, 5])
    outgoing = {}
    incoming = {}
    for (e, (i, j)) in enumerate(pairs):
        outgoing.setdefault((int(i), int(start[j])), []).append(e)
        incoming.setdefault((int(end[i]), int(j)), []).append(e)
    for (groups, score, column) in [(outgoing, f, 14), (incoming, b, 15)]:
        for ids in groups.values():
            values = score[ids]
            for (k, e) in enumerate(ids):
                other = np.delete(values, k)
                result[e, column] = score[e] - (float(other.max()) if len(other) else 0.0)
    return result

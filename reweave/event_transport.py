"""Event count images, DIS displacement, reliability and source probes."""
import numpy as np
import cv2

def sample(field, points, spacing=1.0):
    points = np.asarray(points, np.float32)
    channels = 1 if field.ndim == 2 else field.shape[2]
    result = np.empty((len(points), channels), np.float32)
    source = field.astype(np.float32, copy=False)
    for begin in range(0, len(points), 16000):
        xy = points[begin:begin + 16000] / spacing
        result[begin:begin + len(xy)] = cv2.remap(source, xy[:, 0, None], xy[:, 1, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(len(xy), channels)
    return result

class DenseEventTransport:

    def __init__(self, width, height, slices=3, scale=2):
        (self.width, self.height, self.slices, self.scale) = (width, height, slices, scale)
        (self.w, self.h) = ((width + scale - 1) // scale, (height + scale - 1) // scale)
        self.previous = None
        cv2.setNumThreads(1)
        self.engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        (yy, xx) = np.mgrid[:self.h, :self.w]
        self.grid = np.stack([xx, yy], -1).astype(np.float32)

    def counts(self, events):
        images = np.zeros((self.slices, self.h, self.w), np.float32)
        if events is not None and events.count:
            bins = np.floor((events.t - events.t0) / (events.t1 - events.t0) * self.slices).astype(int)
            x = (events.x / self.scale).astype(int)
            y = (events.y / self.scale).astype(int)
            valid = (bins >= 0) & (bins < self.slices) & (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
            selected = bins[valid]
            np.add.at(images, (selected, y[valid], x[valid]), 1)
        return images

    def images(self, events):
        images = self.counts(events)
        return [cv2.GaussianBlur(np.uint8(np.minimum(np.log1p(im) * 50, 255)), (3, 3), 0) for im in images]

    def update(self, events):
        images = self.images(events)
        if events is None or not events.count:
            self.previous = None
            return (np.zeros((self.h, self.w, 2), np.float32), np.zeros((self.h, self.w), np.float32))
        if self.previous is None:
            self.previous = images[-1]
            return (np.zeros((self.h, self.w, 2), np.float32), np.zeros((self.h, self.w), np.float32))
        coordinates = self.grid.copy()
        confidence = np.ones((self.h, self.w), np.float32)
        for (before, after) in zip([self.previous] + images[:-1], images):
            forward = self.engine.calc(before, after, None)
            reverse = self.engine.calc(after, before, None)
            step = sample(forward, coordinates.reshape(-1, 2)).reshape(self.h, self.w, 2)
            destination = coordinates + step
            back = sample(reverse, destination.reshape(-1, 2)).reshape(self.h, self.w, 2)
            active = cv2.dilate((before > 8).astype(np.float32), np.ones((3, 3), np.uint8))
            activity = sample(active, coordinates.reshape(-1, 2)).reshape(self.h, self.w)
            reliability = np.exp(-np.linalg.norm(step + back, axis=2) / 1.5) * activity
            reliability[(destination[:, :, 0] < 0) | (destination[:, :, 0] >= self.w - 1) | (destination[:, :, 1] < 0) | (destination[:, :, 1] >= self.h - 1)] = 0
            confidence = np.minimum(confidence, reliability)
            coordinates = destination
        self.previous = images[-1]
        return ((coordinates - self.grid) * self.scale, confidence)

def owned_seeds(boxes, width, height, spacing=4, limit=160):
    """Unique support ownership at the source time, using NO future candidates."""
    keys = sorted(boxes)
    if not keys:
        return {}
    (yy, xx) = np.mgrid[2:height:spacing, 2:width:spacing]
    points = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    b = np.stack([boxes[k] for k in keys])
    inside = ((points[:, None] >= b[None, :, :2]) & (points[:, None] <= b[None, :, 2:])).all(2)
    distance = (((points[:, None] - (b[None, :, :2] + b[None, :, 2:]) / 2) / np.maximum(b[None, :, 2:] - b[None, :, :2], 1)) ** 2).sum(2)
    distance[~inside] = np.inf
    owner = distance.argmin(1)
    valid = np.isfinite(distance.min(1))
    result = {}
    for (i, key) in enumerate(keys):
        selected = points[valid & (owner == i)]
        if len(selected) > limit:
            selected = selected[np.linspace(0, len(selected) - 1, limit).astype(int)]
        result[key] = selected
    return result

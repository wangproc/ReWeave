"""Frame-level assignment with motion, appearance and trajectory memory."""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment
from .kalman import BoxKalmanFilter, box_to_measurement, measurement_to_box
from .matching import iou_matrix
from .types import Detection, TrackOutput

@dataclass(frozen=True)
class AssociationConfig:
    high_threshold: float = 0.2
    low_threshold: float = 0.1
    new_track_threshold: float = 0.3
    stage1_iou_threshold: float = 0.3
    low_iou_threshold: float = 0.5
    class_mismatch_penalty: float = 0.25
    observation_velocity_momentum: float = 0.8
    max_age: int = 30
    min_hits: int = 1
    appearance_weight: float = 1.5
    appearance_momentum: float = 0.9
    appearance_min_similarity: float = 0.5
    appearance_min_margin: float = 0.05
    memory_weight: float = 0.5
    memory_length: int = 4

class _Track:

    def __init__(self, track_id: int, detection: Detection, frame_id: int, kf: BoxKalmanFilter, velocity_momentum: float=0.8, appearance_momentum: float=0.9) -> None:
        self.track_id = track_id
        self.class_id = detection.class_id
        (self.mean, self.covariance) = kf.initiate(detection.box)
        self.last_observed_box = detection.box.copy()
        self.last_observed_frame = frame_id
        self.observed_velocity = np.zeros(4, dtype=np.float64)
        self.has_observed_velocity = False
        self._velocity_momentum = velocity_momentum
        self._appearance_momentum = appearance_momentum
        self.score = detection.score
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.removed = False
        self.association = 'new'
        self.appearance = detection.appearance.copy() if detection.appearance is not None else None

    @property
    def box(self) -> np.ndarray:
        return measurement_to_box(self.mean)

    def predict(self, kf: BoxKalmanFilter) -> None:
        (self.mean, self.covariance) = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    @property
    def observation_prediction(self) -> np.ndarray:
        measurement = box_to_measurement(self.last_observed_box)
        if self.has_observed_velocity:
            measurement = measurement + self.observed_velocity * self.time_since_update
        return measurement_to_box(measurement)

    def update(self, detection: Detection, frame_id: int, kf: BoxKalmanFilter, association: str) -> None:
        elapsed = max(frame_id - self.last_observed_frame, 1)
        new_velocity = (box_to_measurement(detection.box) - box_to_measurement(self.last_observed_box)) / elapsed
        if self.has_observed_velocity:
            momentum = np.clip(self._velocity_momentum, 0.0, 1.0)
            self.observed_velocity = momentum * new_velocity + (1.0 - momentum) * self.observed_velocity
        else:
            self.observed_velocity = new_velocity
            self.has_observed_velocity = True
        (self.mean, self.covariance) = kf.update(self.mean, self.covariance, detection.box)
        self.last_observed_box = detection.box.copy()
        self.last_observed_frame = frame_id
        self.score = detection.score
        self.hits += 1
        self.time_since_update = 0
        self.association = association
        if detection.appearance is not None:
            if self.appearance is None:
                self.appearance = detection.appearance.copy()
            else:
                momentum = np.clip(self._appearance_momentum, 0.0, 1.0)
                value = momentum * self.appearance + (1.0 - momentum) * detection.appearance
                norm = float(np.linalg.norm(value))
                self.appearance = value / max(norm, 1e-08)

class MemoryAssociation:

    def __init__(self, relation, config=None):
        self.config = config or AssociationConfig()
        self.relation = relation
        self.kf = BoxKalmanFilter()
        self.tracks = {}
        self.memory = {}
        self.current_roi = {}
        self.next_track_id = 1

    def _match(self, track_ids, detection_ids, detections, threshold):
        if not track_ids or not detection_ids:
            return ([], list(track_ids), list(detection_ids))
        cost = self._motion_cost(track_ids, detection_ids, detections)
        cfg = self.config
        for (row, identity) in enumerate(track_ids):
            if identity not in self.memory:
                continue
            columns = [j for (j, i) in enumerate(detection_ids) if detections[i].source_index in self.current_roi and detections[i].class_id == self.tracks[identity].class_id]
            if not columns:
                continue
            candidates = np.stack([self.current_roi[detections[detection_ids[j]].source_index] for j in columns])
            history = np.repeat(np.mean(self.memory[identity], axis=0)[None], len(columns), axis=0)
            cost[row, columns] += cfg.memory_weight * (0.5 - self.relation.score(history, candidates))
        (n, m) = cost.shape
        valid = np.isfinite(cost) & (cost < 1 - threshold)
        augmented = np.zeros((n, m + n))
        augmented[:, :m] = np.where(valid, cost - (1 - threshold), 1000000.0)
        (ri, ci) = linear_sum_assignment(augmented)
        matched = [(int(i), int(j)) for (i, j) in zip(ri, ci) if j < m and valid[i, j]]
        used_i = {i for (i, j) in matched}
        used_j = {j for (i, j) in matched}
        return ([(track_ids[i], detection_ids[j]) for (i, j) in matched], [k for (i, k) in enumerate(track_ids) if i not in used_i], [k for (j, k) in enumerate(detection_ids) if j not in used_j])

    def update(self, frame, detections, roi):
        cfg = self.config
        self.current_roi = roi
        detections = [d for d in detections if d.score >= cfg.low_threshold]
        for track in self.tracks.values():
            if not track.removed:
                track.predict(self.kf)
        live = [k for (k, t) in self.tracks.items() if not t.removed and t.time_since_update <= cfg.max_age]
        high = [i for (i, d) in enumerate(detections) if d.score >= cfg.high_threshold]
        low = [i for (i, d) in enumerate(detections) if cfg.low_threshold <= d.score < cfg.high_threshold]
        (matches, remaining, unmatched_high) = self._match(live, high, detections, cfg.stage1_iou_threshold)
        for (k, i) in matches:
            self.tracks[k].update(detections[i], frame, self.kf, 'stage1_iou')
        low_tracks = [k for k in remaining if self.tracks[k].time_since_update == 1]
        deferred = [k for k in remaining if k not in set(low_tracks)]
        (matches, remaining, _) = self._match(low_tracks, low, detections, cfg.low_iou_threshold)
        for (k, i) in matches:
            self.tracks[k].update(detections[i], frame, self.kf, 'low_iou')
        for k in deferred + remaining:
            if self.tracks[k].time_since_update > cfg.max_age:
                self.tracks[k].removed = True
        for i in unmatched_high:
            d = detections[i]
            if d.score < cfg.new_track_threshold:
                continue
            t = _Track(self.next_track_id, d, frame, self.kf, velocity_momentum=cfg.observation_velocity_momentum, appearance_momentum=cfg.appearance_momentum)
            self.tracks[t.track_id] = t
            self.next_track_id += 1
        outputs = [TrackOutput(frame, t.track_id, t.box, t.score, t.class_id, t.association) for t in self.tracks.values() if not t.removed and t.time_since_update == 0 and (t.hits >= cfg.min_hits)]
        for (k, t) in self.tracks.items():
            if t.removed or t.last_observed_frame != frame:
                continue
            candidates = [d for d in detections if d.class_id == t.class_id and d.source_index in roi and np.allclose(d.box, t.last_observed_box, atol=1e-05)]
            if candidates:
                d = min(candidates, key=lambda d: abs(d.score - t.score))
                self.memory.setdefault(k, deque(maxlen=cfg.memory_length)).append(roi[d.source_index].copy())
        self.memory = {k: v for (k, v) in self.memory.items() if not self.tracks[k].removed}
        return sorted(outputs, key=lambda x: x.track_id)

    def _motion_cost(self, track_ids: list[int], detection_ids: list[int], detections: list[Detection]) -> np.ndarray:
        if not track_ids or not detection_ids:
            return np.empty((len(track_ids), len(detection_ids)), dtype=np.float64)
        boxes_t = np.stack([self.tracks[track_id].box for track_id in track_ids])
        observation_boxes = np.stack([self.tracks[track_id].observation_prediction for track_id in track_ids])
        boxes_d = np.stack([detections[index].box for index in detection_ids])
        similarity = np.maximum(iou_matrix(boxes_t, boxes_d), iou_matrix(observation_boxes, boxes_d))
        cost = 1.0 - similarity
        weight = max(float(self.config.appearance_weight), 0.0)
        for (row, track_id) in enumerate(track_ids):
            track_appearance = self.tracks[track_id].appearance
            if track_appearance is None:
                continue
            track_norm = max(float(np.linalg.norm(track_appearance)), 1e-08)
            candidate_columns = np.arange(len(detection_ids))
            similarities = []
            valid_columns = []
            for col in candidate_columns:
                detection_id = detection_ids[int(col)]
                detection_appearance = detections[detection_id].appearance
                if detection_appearance is None:
                    continue
                detection_norm = max(float(np.linalg.norm(detection_appearance)), 1e-08)
                cosine = float(np.clip(np.dot(track_appearance, detection_appearance) / (track_norm * detection_norm), -1.0, 1.0))
                similarities.append(cosine)
                valid_columns.append(int(col))
            if len(similarities) < len(candidate_columns):
                continue
            ordered_similarity = np.sort(np.asarray(similarities))[::-1]
            if ordered_similarity[0] < self.config.appearance_min_similarity:
                continue
            if len(ordered_similarity) >= 2 and ordered_similarity[0] - ordered_similarity[1] < self.config.appearance_min_margin:
                continue
            for (col, cosine) in zip(valid_columns, similarities):
                cost[row, col] += weight * (0.5 - cosine)
        for (row, track_id) in enumerate(track_ids):
            track = self.tracks[track_id]
            for (col, detection_id) in enumerate(detection_ids):
                detection = detections[detection_id]
                if track.class_id != detection.class_id:
                    cost[row, col] += self.config.class_mismatch_penalty
        return cost

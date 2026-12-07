from __future__ import annotations

import numpy as np

from .types import as_box


def box_to_measurement(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = as_box(box)
    return np.asarray(((x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1))


def measurement_to_box(measurement: np.ndarray) -> np.ndarray:
    cx, cy, width, height = measurement[:4]
    width = max(float(width), 1.0)
    height = max(float(height), 1.0)
    return np.asarray((cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5))


class BoxKalmanFilter:
    """Small constant-velocity KF over (cx, cy, width, height)."""

    def initiate(self, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        measurement = box_to_measurement(box)
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = measurement
        scale = max(measurement[2], measurement[3], 10.0)
        covariance = np.diag(
            np.square((0.10 * scale, 0.10 * scale, 0.10 * scale, 0.10 * scale,
                       0.50 * scale, 0.50 * scale, 0.25 * scale, 0.25 * scale))
        )
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray, dt: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        motion = np.eye(8, dtype=np.float64)
        motion[:4, 4:] = np.eye(4) * dt
        scale = max(float(mean[2]), float(mean[3]), 10.0)
        process = np.diag(
            np.square((0.03 * scale, 0.03 * scale, 0.02 * scale, 0.02 * scale,
                       0.08 * scale, 0.08 * scale, 0.04 * scale, 0.04 * scale))
        )
        return motion @ mean, motion @ covariance @ motion.T + process

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        box: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        observation = np.zeros((4, 8), dtype=np.float64)
        observation[:, :4] = np.eye(4)
        measurement = box_to_measurement(box)
        scale = max(float(measurement[2]), float(measurement[3]), 10.0)
        noise = np.diag(np.square(np.full(4, 0.06 * scale)))
        innovation = measurement - observation @ mean
        innovation_covariance = observation @ covariance @ observation.T + noise
        gain = covariance @ observation.T @ np.linalg.inv(innovation_covariance)
        updated_mean = mean + gain @ innovation
        identity = np.eye(8)
        residual = identity - gain @ observation
        updated_covariance = residual @ covariance @ residual.T + gain @ noise @ gain.T
        return updated_mean, updated_covariance

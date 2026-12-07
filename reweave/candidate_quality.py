from typing import Sequence
import numpy as np
from .types import Detection

def candidate_quality_scalars(detection: Detection, query_index: int, frame_candidate_count: int, sensor_width: int=346, sensor_height: int=260) -> np.ndarray:
    size = np.maximum(detection.box[2:] - detection.box[:2], 1.0)
    center = (detection.box[:2] + detection.box[2:]) * 0.5
    distances = np.asarray((detection.box[0], detection.box[1], sensor_width - detection.box[2], sensor_height - detection.box[3]), dtype=np.float64)
    border_proximity = float(np.clip(np.min(distances) / max(sensor_width, sensor_height), -1.0, 1.0))
    sensor_area = max(sensor_width * sensor_height, 1)
    return np.asarray((detection.score, float(detection.class_id == 3), center[0] / sensor_width, center[1] / sensor_height, np.log(size[0] / sensor_width), np.log(size[1] / sensor_height), np.log(np.prod(size) / sensor_area), border_proximity, query_index / 299.0, min(frame_candidate_count, 300) / 300.0), dtype=np.float32)

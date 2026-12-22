"""
Finds text that stays at one place during the whole video: a translucent watermark or a channel name.

Averaging what is locally brighter than its surroundings over many moments of the video lets the
scene and the changing subtitles cancel out, while such an overlay adds up until it can be read.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vsf_core.detector import probe_video
from vsf_core.models import ScanConfig

SAMPLES = 60
MIN_RANGE_MS = 120_000  # in a short clip one subtitle could look permanent
_STEP_LIMIT = 25.0  # one moment may not outweigh the others


def average_local_contrast(frames: list[np.ndarray]) -> np.ndarray:
    """Grey image (0..255) of what is brighter than its surroundings in most of the frames."""
    total = np.zeros(frames[0].shape[:2], np.float32)
    window = max(9, int(0.018 * frames[0].shape[1]) | 1)
    for frame in frames:
        value = frame.max(axis=2).astype(np.float32)
        total += np.clip(value - cv2.blur(value, (window, window)), -_STEP_LIMIT, _STEP_LIMIT)
    return np.clip(total * (12.0 / len(frames)), 0, 255).astype(np.uint8)


def static_overlay_image(video_path: str | Path, config: ScanConfig) -> np.ndarray | None:
    """BGR picture of the permanent overlays inside config.roi, or None when the range is too short."""
    meta = probe_video(video_path)
    start = max(0, config.start_ms)
    end = meta.duration_ms if config.end_ms <= 0 else min(meta.duration_ms or config.end_ms, config.end_ms)
    if end - start < MIN_RANGE_MS:
        return None
    x1, y1, x2, y2 = config.roi.to_pixel_rect(meta.width, meta.height)
    cap = cv2.VideoCapture(meta.path)
    frames: list[np.ndarray] = []
    try:
        for i in range(SAMPLES):
            cap.set(cv2.CAP_PROP_POS_MSEC, start + (i + 0.5) * (end - start) / SAMPLES)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame[y1:y2, x1:x2].copy())
    finally:
        cap.release()
    if len(frames) < SAMPLES // 2:
        return None
    return cv2.cvtColor(average_local_contrast(frames), cv2.COLOR_GRAY2BGR)

"""
Finds what stays at one place during the whole video, a translucent watermark or a channel name, and takes it out.

Averaging what is locally brighter than its surroundings over many moments of the video lets the
scene and the changing subtitles cancel out, while such an overlay adds up until it can be read.

A translucent overlay is blended into every frame in the same way: shown = (1 - a) * scene + a * colour.
From the same moments a (for every pixel) and the colour can be measured, so the scene is computed
back exactly. Subtitles need no protection: their letters come out as they were before the blending.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from vsf_core.detector import probe_video
from vsf_core.models import ScanConfig

SAMPLES = 60
MIN_RANGE_MS = 120_000  # in a short clip one subtitle could look permanent
_STEP_LIMIT = 25.0  # one moment may not outweigh the others

# Measuring a translucent overlay
_CALM = 90  # a neighbourhood with a larger range of levels holds a subtitle or a busy scene
_MIN_CALM_SHARE = 0.2  # of the moments must be calm around a pixel to judge it
_ALWAYS = 0.9  # share of the calm moments in which the pixel stands out in the same direction
_MIN_CONTRAST = 6.0
_MIN_SIZE = 0.0005  # of the picture; smaller remains are not worth the work
_MAX_SIZE = 0.15  # of the picture; more than that is a scene that never changes
_MIN_SCENE_CHANGE = 12.0  # levels; under a scene that stays the same, overlay and scene cannot be told apart
_MAX_ERROR = 15.0  # levels; an overlay of one colour and strength explains what is shown better than that
_MIN_ALPHA, _MAX_ALPHA = 0.03, 0.6  # a (nearly) opaque logo leaves nothing to compute back


@dataclass(frozen=True)
class StaticOverlay:
    """`picture`: BGR image of the permanent text that is still there after `erase`, to be read once."""

    picture: np.ndarray
    alpha: np.ndarray | None = None  # share of the overlay per pixel, for the part of the crop that it covers
    colour: tuple[float, float, float] = (255.0, 255.0, 255.0)
    left: int = 0
    top: int = 0

    @cached_property
    def _inverse(self) -> tuple[np.ndarray, np.ndarray]:
        """(factor, offset) that turn what is shown into the scene."""
        alpha = cv2.merge([self.alpha] * 3)
        return 1.0 / (1.0 - alpha), alpha * np.asarray(self.colour, np.float32) / (1.0 - alpha)

    def erase(self, crop: np.ndarray) -> None:
        """Turn the crop into what it was before the overlay was blended into it."""
        if self.alpha is None:
            return
        height, width = self.alpha.shape
        part = crop[self.top : self.top + height, self.left : self.left + width]
        factor, offset = self._inverse
        part[:] = cv2.subtract(cv2.multiply(part, factor, dtype=cv2.CV_32F), offset, dtype=cv2.CV_8U)


def _window(width: int) -> int:
    return max(9, int(0.018 * width) | 1)


def average_local_contrast(frames: list[np.ndarray]) -> np.ndarray:
    """Grey image (0..255) of what is brighter than its surroundings in most of the frames."""
    total = np.zeros(frames[0].shape[:2], np.float32)
    window = _window(frames[0].shape[1])
    for frame in frames:
        value = frame.max(axis=2).astype(np.float32)
        total += np.clip(value - cv2.blur(value, (window, window)), -_STEP_LIMIT, _STEP_LIMIT)
    return np.clip(total * (12.0 / len(frames)), 0, 255).astype(np.uint8)


def _permanent_marks(frames: list[np.ndarray], calm: list[np.ndarray]) -> np.ndarray:
    """Mask of pixels that are brighter (or all darker) than their surroundings in every calm moment."""
    height, width = frames[0].shape[:2]
    window = _window(width)
    times, total, above, below = (np.zeros((height, width), np.float32) for _ in range(4))
    for frame, ok in zip(frames, calm):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        contrast = (grey - cv2.blur(grey, (window, window))) * ok
        times += ok
        total += contrast
        above += contrast > 0
        below += contrast < 0
    enough = times >= max(1.0, _MIN_CALM_SHARE * len(frames))
    bright = enough & (above >= _ALWAYS * times) & (total >= _MIN_CONTRAST * times)
    dark = enough & (below >= _ALWAYS * times) & (total <= -_MIN_CONTRAST * times)
    # A bright mark makes its surroundings look a little dark, and the other way round: the mark differs more
    mean = total / np.maximum(times, 1.0)
    strength = [float(np.abs(mean[side]).max(initial=0.0)) for side in (bright, dark)]
    return bright if strength[0] >= strength[1] else dark


def _blur_of(frame: np.ndarray, free: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """Blurred frame made of its `free` pixels only; from a wider area where the window holds hardly any."""
    chosen = frame * free[:, :, None]
    share = cv2.blur(free, window)
    wide = tuple(3 * side for side in window)
    near = cv2.blur(chosen, window) / np.maximum(share, 0.05)[:, :, None]
    if share.min() >= 0.05:
        return near
    far = cv2.blur(chosen, wide) / np.maximum(cv2.blur(free, wide), 0.05)[:, :, None]
    return np.where(share[:, :, None] >= 0.05, near, far)


def measure_overlay(frames: list[np.ndarray]) -> tuple[np.ndarray, tuple[float, float, float]] | None:
    """(alpha of every pixel, BGR colour) of the translucent overlay in these moments, or None."""
    height, width = frames[0].shape[:2]
    window = (_window(width),) * 2
    around = np.ones(window, np.uint8)
    calm = []
    for frame in frames:
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        calm.append(cv2.subtract(cv2.dilate(grey, around), cv2.erode(grey, around)) < _CALM)
    marks = _permanent_marks(frames, calm)
    if not _MIN_SIZE <= np.count_nonzero(marks) / marks.size <= _MAX_SIZE:
        return None

    # The scene under the marks is estimated from the pixels between them
    near = cv2.dilate(marks.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    free = (~near).astype(np.float32)
    scenes = [_blur_of(frame, free, window) for frame in frames]

    used = np.array([ok[marks] for ok in calm])
    shown = np.array([frame[marks] for frame in frames], np.float32)[used]
    scene = np.array([s[marks] for s in scenes])[used]
    colour = []
    for channel in range(3):
        if scene[:, channel].std() < _MIN_SCENE_CHANGE:
            return None
        keep, added = np.polyfit(scene[:, channel], shown[:, channel], 1)
        error = float((shown[:, channel] - keep * scene[:, channel] - added).std())
        if error > _MAX_ERROR or not _MIN_ALPHA <= 1.0 - keep <= _MAX_ALPHA:
            return None
        colour.append(float(np.clip(added / (1.0 - keep), 0, 255)))

    above, below = (np.zeros((height, width), np.float32) for _ in range(2))
    for frame, s, ok in zip(frames, scenes, calm):
        towards = np.asarray(colour, np.float32) - s
        above += ((frame - s) * towards).sum(axis=2) * ok
        below += (towards * towards).sum(axis=2) * ok
    alpha = np.where(near, above / np.maximum(below, 1.0), 0.0)
    alpha[alpha < 0.01] = 0.0
    return np.minimum(alpha, _MAX_ALPHA).astype(np.float32), (colour[0], colour[1], colour[2])


def overlay_of(frames: list[np.ndarray]) -> StaticOverlay:
    """What is permanent in these moments of a video."""
    found = measure_overlay(frames)
    if found is None:
        return StaticOverlay(cv2.cvtColor(average_local_contrast(frames), cv2.COLOR_GRAY2BGR))
    alpha, colour = found
    x, y, w, h = cv2.boundingRect((alpha > 0).astype(np.uint8))
    overlay = StaticOverlay(frames[0], alpha[y : y + h, x : x + w].copy(), colour, x, y)
    rest = [frame.copy() for frame in frames]
    for frame in rest:
        overlay.erase(frame)
    return replace(overlay, picture=cv2.cvtColor(average_local_contrast(rest), cv2.COLOR_GRAY2BGR))


def learn_static_overlay(
    video_path: str | Path, config: ScanConfig, should_cancel: Callable[[], bool] | None = None
) -> StaticOverlay | None:
    """The permanent overlay inside config.roi, or None when the range is too short to tell."""
    meta = probe_video(video_path)
    start = max(0, config.start_ms)
    end = meta.duration_ms if config.end_ms <= 0 else min(meta.duration_ms or config.end_ms, config.end_ms)
    if end - start < MIN_RANGE_MS:
        return None
    x1, y1, x2, y2 = config.roi.to_pixel_rect(meta.width, meta.height)

    def read(numbers: range) -> list[np.ndarray]:
        frames = []
        cap = cv2.VideoCapture(meta.path)
        try:
            for i in numbers:
                if should_cancel and should_cancel():
                    break
                cap.set(cv2.CAP_PROP_POS_MSEC, start + (i + 0.5) * (end - start) / SAMPLES)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame[y1:y2, x1:x2].copy())
        finally:
            cap.release()
        return frames

    readers = max(1, min(4, (os.cpu_count() or 2) // 2))
    size = -(-SAMPLES // readers)
    with ThreadPoolExecutor(readers, thread_name_prefix="vsf-overlay") as pool:
        parts = pool.map(read, [range(i, min(SAMPLES, i + size)) for i in range(0, SAMPLES, size)])
        frames = [frame for part in parts for frame in part]
    return overlay_of(frames) if len(frames) >= SAMPLES // 2 else None

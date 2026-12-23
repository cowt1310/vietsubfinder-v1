"""Finding the watermark that stays on screen during the whole video, and taking it out of the frames."""

import pickle

import cv2
import numpy as np
import pytest

from vsf_core.models import ROIBox, ScanConfig
from vsf_core.static_overlay import average_local_contrast, learn_static_overlay, measure_overlay, overlay_of

MARK = np.zeros((120, 640), np.uint8)
cv2.putText(MARK, "WATERMARK OF A SITE", (180, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)


def _scenes(count: int = 60, seed: int = 3):
    """Changing scenes, each with a line of white text with a dark outline that runs over the mark's row."""
    rng = np.random.default_rng(seed)
    for i in range(count):
        low = int(rng.integers(0, 150))
        scene = rng.integers(low, low + 60, (4, 12, 3), np.uint8)
        frame = cv2.resize(scene, (640, 120), interpolation=cv2.INTER_CUBIC)
        for colour, width in (((20, 20, 20), 6), ((255, 255, 255), 2)):
            cv2.putText(frame, f"line {i * 7919}", (150 + i, 50 + 7 * i % 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, width)
        yield frame


def _blend(frame: np.ndarray, colour=(255, 255, 255), alpha: float = 0.1) -> np.ndarray:
    share = (MARK / 255.0 * alpha)[:, :, None]
    return np.clip(np.rint(frame * (1 - share) + share * np.array(colour)), 0, 255).astype(np.uint8)


def test_translucent_mark_stands_out_and_changing_subtitles_do_not():
    image = average_local_contrast([_blend(f, alpha=0.2) for f in _scenes()])
    on_mark = image[MARK == 255].mean()
    assert on_mark > 70
    assert on_mark > 5 * image[MARK == 0].mean()


@pytest.mark.parametrize("colour, alpha", [((255, 255, 255), 0.1), ((0, 0, 0), 0.4), ((40, 200, 250), 0.3)])
def test_translucent_mark_is_taken_out_and_subtitles_on_it_come_back(colour, alpha):
    overlay = overlay_of([_blend(f, colour, alpha) for f in _scenes()])
    assert overlay.alpha is not None
    ink = MARK == 255
    before, after, letters = [], [], 0
    for clean in _scenes(20, seed=8):
        marked = _blend(clean, colour, alpha)
        restored = marked.copy()
        overlay.erase(restored)
        before.append(np.abs(marked[ink].astype(int) - clean[ink]).mean())
        after.append(np.abs(restored[ink].astype(int) - clean[ink]).mean())
        white = ink & (clean.min(axis=2) == 255)
        letters += np.count_nonzero(white)
        if white.any():
            assert restored[white].min() >= 235
        assert np.array_equal(restored[:50, :], marked[:50, :])  # nothing else is touched
    assert letters > 100
    assert np.mean(after) < 0.25 * np.mean(before)
    assert overlay.picture[ink].mean() < 30  # nothing readable is left


def test_video_without_overlay_is_not_touched():
    overlay = overlay_of(list(_scenes()))
    assert overlay.alpha is None
    frame = next(_scenes())
    before = frame.copy()
    overlay.erase(frame)
    assert np.array_equal(frame, before)


def test_scene_that_never_changes_is_not_taken_for_an_overlay():
    scene = cv2.cvtColor(MARK, cv2.COLOR_GRAY2BGR) // 4 + 60
    rng = np.random.default_rng(1)
    frames = [np.clip(scene + rng.integers(-3, 4, scene.shape), 0, 255).astype(np.uint8) for _ in range(60)]
    assert measure_overlay(frames) is None


def test_opaque_logo_is_left_in_and_can_be_read():
    overlay = overlay_of([_blend(f, alpha=1.0) for f in _scenes()])
    assert overlay.alpha is None
    assert overlay.picture[MARK == 255].mean() > 100


def test_overlay_can_be_sent_to_the_scan_processes():
    overlay = overlay_of([_blend(f) for f in _scenes()])
    copy = pickle.loads(pickle.dumps(overlay))
    frame, same = _blend(next(_scenes())), _blend(next(_scenes()))
    overlay.erase(frame)
    copy.erase(same)
    assert np.array_equal(frame, same)


def test_short_clip_has_no_permanent_overlay(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 120))
    for frame in _scenes(50):
        writer.write(_blend(frame))
    writer.release()
    assert learn_static_overlay(path, ScanConfig(roi=ROIBox(0, 0, 1, 1))) is None


def test_overlay_is_learned_from_a_video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 1, (640, 120))
    for frame in _scenes(130):
        writer.write(_blend(frame, alpha=0.2))
    writer.release()
    overlay = learn_static_overlay(path, ScanConfig(roi=ROIBox(0, 0, 1, 1)))
    assert overlay is not None and overlay.alpha is not None
    assert abs(float(np.median(overlay.alpha[overlay.alpha > 0.15])) - 0.2) < 0.03

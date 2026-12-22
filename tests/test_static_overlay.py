"""Finding the watermark that stays on screen during the whole video."""

import cv2
import numpy as np

from vsf_core.models import ROIBox, ScanConfig
from vsf_core.static_overlay import average_local_contrast, static_overlay_image


def _frames(count: int = 60):
    rng = np.random.default_rng(3)
    mark = np.zeros((120, 640), np.uint8)
    cv2.putText(mark, "WATERMARK", (180, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 3)
    for i in range(count):
        scene = cv2.resize(rng.integers(0, 200, (8, 40, 3), np.uint8), (640, 120), interpolation=cv2.INTER_CUBIC)
        frame = np.where(mark[:, :, None] > 0, np.minimum(255, scene.astype(int) + 35), scene).astype(np.uint8)
        cv2.putText(frame, f"line {i * 7919}", (150 + i, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        yield frame, mark


def test_translucent_mark_stands_out_and_changing_subtitles_do_not():
    pairs = list(_frames())
    image, mark = average_local_contrast([f for f, _ in pairs]), pairs[0][1]
    on_mark, subtitle_rows = image[mark > 0].mean(), image[10:55]
    assert on_mark > 100
    assert on_mark > 2.5 * subtitle_rows.mean()
    assert on_mark > 5 * image[70:][mark[70:] == 0].mean()


def test_short_clip_has_no_permanent_overlay(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 120))
    for frame, _ in _frames(50):
        writer.write(frame)
    writer.release()
    assert static_overlay_image(path, ScanConfig(roi=ROIBox(0, 0, 1, 1))) is None

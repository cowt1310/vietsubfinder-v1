"""Tests for the scan mode that follows the original C++ VideoSubFinder rules."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from vsf_core import original_detector
from vsf_core.models import ROIBox, ScanConfig
from vsf_core.original_detector import (
    OriginalRules,
    analyse_image,
    iter_original_segments,
    second_filtration,
)
from vsf_core.stable_reader import LineRead

FPS = 25.0
W, H = 640, 360
FRAME_MS = 1000.0 / FPS


def _draw_line(frame: np.ndarray, text: str, baseline: int, center_x: int = W // 2) -> None:
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.8
    (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
    org = (center_x - tw // 2, baseline)
    cv2.putText(frame, text, org, font, scale, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, scale, (255, 255, 255), 2, cv2.LINE_AA)


def _make_video(path: Path, n_frames: int, cues, background: str = "flat", spacing: int = 34) -> Path:
    """cues: list of (first_frame, last_frame_exclusive, [lines], center_x)."""
    rng = np.random.default_rng(7)
    if background == "moving":
        texture = cv2.resize(rng.integers(0, 255, (60, 300, 3), dtype=np.uint8), (W * 3, H), interpolation=cv2.INTER_CUBIC)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    assert writer.isOpened()
    for i in range(n_frames):
        if background == "moving":
            x = (i * 7) % (W * 2)
            frame = texture[:, x : x + W].copy()
        else:
            frame = np.full((H, W, 3), 70, np.uint8)
            frame[:, :, 0] = np.linspace(40, 110, W, dtype=np.uint8)
        for first, last, lines, *cx in cues:
            if first <= i < last:
                for k, text in enumerate(reversed(lines)):
                    _draw_line(frame, text, 335 - k * spacing, *(cx or [W // 2]))
        writer.write(frame)
    writer.release()
    return path


def _scan(path: Path, **kwargs):
    cfg = ScanConfig(roi=ROIBox(0.0, 0.70, 1.0, 1.0), detector="original", **kwargs)
    return list(iter_original_segments(path, cfg))


def _assert_bounds(seg, first: int, last: int, tol_frames: int = 1) -> None:
    tol = tol_frames * FRAME_MS + 1
    assert abs(seg.start_ms - first * FRAME_MS) <= tol, (seg.start_ms, first * FRAME_MS)
    assert abs(seg.end_ms - last * FRAME_MS) <= tol, (seg.end_ms, last * FRAME_MS)


def _strip_image(w: int, runs) -> np.ndarray:
    im = np.zeros((12, w), np.uint8)
    for a, b in runs:
        im[3:9, a:b] = 255
    return im


RULES = OriginalRules(frame_w=W, frame_h=H)


def test_second_filtration_keeps_centred_text_row():
    im = _strip_image(W, [(250, 300), (310, 390)])
    out, found = second_filtration(im, im.copy(), 0, 11, RULES)
    assert found
    assert np.array_equal(out[3:9], im[3:9])


def test_second_filtration_drops_distant_side_blob_but_keeps_centre():
    im = _strip_image(W, [(5, 25), (250, 390)])
    out, found = second_filtration(im, im.copy(), 0, 11, RULES)
    assert found
    assert not out[:, :30].any()
    assert out[3:9, 250:390].all()


def test_second_filtration_drops_text_entirely_right_of_centre():
    im = _strip_image(W, [(400, 520)])
    out, found = second_filtration(im, im.copy(), 0, 11, RULES)
    assert not found
    assert not out.any()


def test_second_filtration_drops_rows_with_too_few_edge_points():
    im = _strip_image(W, [(250, 390)])
    out, found = second_filtration(im, np.zeros_like(im), 0, 11, RULES)
    assert not found
    assert not out.any()


def test_analyse_image_requires_minimum_text_length():
    assert analyse_image(_strip_image(W, [(300, 340)]), None, RULES)
    assert not analyse_image(_strip_image(W, [(315, 322)]), None, RULES)


def test_analyse_image_rejects_text_starting_in_right_half():
    assert not analyse_image(_strip_image(W, [(330, 420)]), None, RULES)


def test_single_cue_has_exact_bounds(tmp_path):
    segs = _scan(_make_video(tmp_path / "a.avi", 90, [(20, 60, ["Hello my friend"])]))
    assert len(segs) == 1
    _assert_bounds(segs[0], 20, 60)


def test_shortest_supported_cue_is_found_and_shorter_flash_is_ignored(tmp_path):
    cues = [(20, 29, ["Yes"]), (60, 65, ["Flash text"])]
    segs = _scan(_make_video(tmp_path / "a.avi", 100, cues))
    assert len(segs) == 1
    _assert_bounds(segs[0], 20, 29)


def test_long_cue_is_not_split(tmp_path):
    segs = _scan(_make_video(tmp_path / "a.avi", 190, [(15, 170, ["This line stays for a while"])]))
    assert len(segs) == 1
    _assert_bounds(segs[0], 15, 170)


def test_frames_inside_a_long_cue_are_mostly_not_analysed(tmp_path, monkeypatch):
    analysed = []
    real = original_detector._analyse_frame
    monkeypatch.setattr(
        original_detector, "_analyse_frame", lambda pos, *rest: analysed.append(pos) or real(pos, *rest)
    )
    video = _make_video(tmp_path / "a.avi", 260, [(20, 240, ["VERY LONG SENTENCE"])])
    segs = _scan(video)
    assert len(segs) == 1
    _assert_bounds(segs[0], 20, 240)
    assert len(analysed) < 130


def test_back_to_back_cues_are_separated(tmp_path):
    cues = [(20, 50, ["Where are you going"]), (50, 80, ["Back to the village"]), (80, 110, ["Wait for me please"])]
    segs = _scan(_make_video(tmp_path / "a.avi", 130, cues))
    assert len(segs) == 3
    for seg, (first, last, _) in zip(segs, cues):
        _assert_bounds(seg, first, last)


def test_two_line_cue_is_one_segment(tmp_path):
    segs = _scan(_make_video(tmp_path / "a.avi", 80, [(20, 55, ["First line of text", "and the second line"])]))
    assert len(segs) == 1
    _assert_bounds(segs[0], 20, 55)


LONG_LINE = "MAY LO LINH DAN VO DANG MOI LUYEN"


def test_line_added_above_a_line_that_stays_starts_a_new_segment(tmp_path):
    cues = [(20, 60, [LONG_LINE]), (40, 60, ["- NHANH", ""], W // 2)]
    video = _make_video(tmp_path / "a.avi", 90, cues, spacing=26)
    segs = _scan(video)
    assert len(segs) == 2
    _assert_bounds(segs[0], 20, 40)
    _assert_bounds(segs[1], 40, 60)


def test_cue_whose_second_line_appears_a_moment_later_keeps_its_start(tmp_path):
    cues = [(20, 40, [LONG_LINE]), (25, 40, ["- NHANH", ""], W // 2)]
    video = _make_video(tmp_path / "a.avi", 70, cues, spacing=26)
    segs = _scan(video)
    assert len(segs) == 1
    _assert_bounds(segs[0], 20, 40)


def test_line_that_leaves_before_the_other_line_ends_the_segment(tmp_path):
    cues = [(20, 60, [LONG_LINE]), (20, 40, ["- NHANH", ""], W // 2)]
    video = _make_video(tmp_path / "a.avi", 90, cues, spacing=26)
    segs = _scan(video)
    assert len(segs) == 2
    _assert_bounds(segs[0], 20, 40)
    _assert_bounds(segs[1], 40, 60)


def test_left_and_right_aligned_cues_need_the_any_alignment(tmp_path):
    cues = [(20, 45, ["LEFT LINE"], 90), (60, 85, ["RIGHT LINE"], 540), (100, 125, ["MIDDLE"], W // 2)]
    video = _make_video(tmp_path / "a.avi", 140, cues)
    assert len(_scan(video)) < 3
    segs = _scan(video, text_alignment="any")
    assert len(segs) == 3
    for seg, (first, last, *_rest) in zip(segs, cues):
        _assert_bounds(seg, first, last)


def test_unknown_alignment_is_refused():
    with pytest.raises(ValueError):
        OriginalRules(frame_w=W, frame_h=H, alignment="diagonal")


def test_moving_background_without_text_gives_nothing(tmp_path):
    assert _scan(_make_video(tmp_path / "a.avi", 100, [], background="moving")) == []


def test_cue_over_moving_background(tmp_path):
    video = _make_video(tmp_path / "a.avi", 110, [(25, 75, ["Text on busy picture"])], background="moving")
    segs = _scan(video)
    # The C++ program reports exactly these two pieces on this clip (compiled and run on 2026-12-22)
    assert [(s.start_ms, s.end_ms) for s in segs] == [(1480, 1800), (1920, 3000)]


def test_black_video_gives_nothing(tmp_path):
    writer = cv2.VideoWriter(str(tmp_path / "b.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _ in range(40):
        writer.write(np.zeros((H, W, 3), np.uint8))
    writer.release()
    assert _scan(tmp_path / "b.avi") == []


def test_cue_still_on_screen_when_video_ends_is_kept(tmp_path):
    segs = _scan(_make_video(tmp_path / "a.avi", 60, [(25, 60, ["Until the very end"])]))
    assert len(segs) == 1
    _assert_bounds(segs[0], 25, 60)


def test_cue_cut_by_scan_end_is_kept(tmp_path):
    video = _make_video(tmp_path / "a.avi", 120, [(25, 100, ["Longer than the scan"])])
    segs = _scan(video, end_ms=2400)
    assert len(segs) == 1
    _assert_bounds(segs[0], 25, 60)


def test_scan_start_skips_earlier_cues(tmp_path):
    video = _make_video(tmp_path / "a.avi", 130, [(10, 40, ["Early line"]), (80, 110, ["Later line"])])
    segs = _scan(video, start_ms=2000)
    assert len(segs) == 1
    _assert_bounds(segs[0], 80, 110)


def test_segment_crop_shows_the_text_and_has_roi_size(tmp_path):
    seg = _scan(_make_video(tmp_path / "a.avi", 90, [(20, 60, ["Hello my friend"])]))[0]
    assert seg.raw_crop_bgr.shape == (108, W, 3)
    assert np.count_nonzero(seg.raw_crop_bgr.min(axis=2) > 220) > 200


def test_cancel_stops_the_scan(tmp_path):
    video = _make_video(tmp_path / "a.avi", 90, [(20, 60, ["Hello my friend"])])
    cfg = ScanConfig(roi=ROIBox(0.0, 0.70, 1.0, 1.0), detector="original")
    assert list(iter_original_segments(video, cfg, should_cancel=lambda: True)) == []


def test_progress_reaches_total(tmp_path):
    video = _make_video(tmp_path / "a.avi", 90, [(20, 60, ["Hello my friend"])])
    cfg = ScanConfig(roi=ROIBox(0.0, 0.70, 1.0, 1.0), detector="original")
    calls = []
    list(iter_original_segments(video, cfg, progress_cb=lambda d, t, f: calls.append((d, t))))
    assert calls[-1][0] == calls[-1][1]


def test_pipeline_uses_original_detector_only_when_selected(tmp_path):
    from vsf_core.pipeline import run_extraction_pipeline

    class NoOcr:
        device_label = "none"

    # 6 s cue: the default detector cuts it every 1.4 s, the original rules keep it whole
    video = _make_video(tmp_path / "a.avi", 190, [(15, 165, ["This line stays for a while"])])
    roi = ROIBox(0.0, 0.70, 1.0, 1.0)
    original = run_extraction_pipeline(video, ScanConfig(roi=roi, language="images_only", detector="original"), NoOcr())
    default = run_extraction_pipeline(video, ScanConfig(roi=roi, language="images_only"), NoOcr())
    assert len(original) == 1
    assert len(default) > 1


def test_unknown_detector_name_is_rejected(tmp_path):
    from vsf_core.pipeline import run_extraction_pipeline

    video = _make_video(tmp_path / "a.avi", 10, [])
    with pytest.raises(ValueError):
        run_extraction_pipeline(video, ScanConfig(language="images_only", detector="nope"), object())


def test_large_video_is_analysed_smaller_but_crops_stay_full_size(tmp_path):
    small = _make_video(tmp_path / "s.avi", 70, [(20, 50, ["Hello my friend"])])
    cap = cv2.VideoCapture(str(small))
    writer = cv2.VideoWriter(str(tmp_path / "l.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W * 3, H * 3))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.resize(frame, (W * 3, H * 3), interpolation=cv2.INTER_CUBIC))
    cap.release()
    writer.release()
    analysed = []
    real = original_detector._frame_masks

    def spy(bgr, rules):
        analysed.append((bgr.shape[:2], rules.frame_h))
        return real(bgr, rules)

    original_detector._frame_masks = spy
    try:
        segs = _scan(tmp_path / "l.avi")
    finally:
        original_detector._frame_masks = real
    assert set(analysed) == {((216, 1280), 720)}
    assert len(segs) == 1
    _assert_bounds(segs[0], 20, 50)
    assert segs[0].raw_crop_bgr.shape == (324, W * 3, 3)


def test_faint_static_noise_is_not_text(tmp_path):
    noise = np.random.default_rng(3).integers(60, 72, (H, W, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(str(tmp_path / "n.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _ in range(40):
        writer.write(noise)
    writer.release()
    assert _scan(tmp_path / "n.avi") == []


def test_dim_subtitle_is_still_found(tmp_path):
    writer = cv2.VideoWriter(str(tmp_path / "d.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(60):
        frame = np.full((H, W, 3), 60, np.uint8)
        if 20 <= i < 45:
            cv2.putText(frame, "Dim grey words", (220, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 120, 120), 2, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
    segs = _scan(tmp_path / "d.avi")
    assert len(segs) == 1
    _assert_bounds(segs[0], 20, 45)


def test_parallel_scan_gives_the_same_segments_as_one_process(tmp_path, monkeypatch):
    cues, t, k = [], 12, 0
    lengths, gaps = [30, 12, 55, 20, 41], [0, 9, 26]
    texts = ["Where are you going", "Wait", "Back to the village now", "Never again"]
    while t < 640:
        cues.append((t, t + lengths[k % 5], [texts[k % 4]]))
        t += lengths[k % 5] + gaps[k % 3]
        k += 1
    video = _make_video(tmp_path / "long.avi", 700, cues)
    monkeypatch.setattr(original_detector, "_scan_processes", lambda: 1)
    single = [(s.start_ms, s.end_ms) for s in _scan(video)]
    monkeypatch.setattr(original_detector, "_scan_processes", lambda: 2)
    monkeypatch.setattr(original_detector, "CHUNK_MS", 5000)
    calls = []
    cfg = ScanConfig(roi=ROIBox(0.0, 0.70, 1.0, 1.0), detector="original")
    segs = list(iter_original_segments(video, cfg, progress_cb=lambda d, t, f: calls.append((d, t))))
    assert len(single) == len(cues)
    assert [(s.start_ms, s.end_ms) for s in segs] == single
    assert calls[-1][0] == calls[-1][1]


def test_parallel_scan_can_be_cancelled(tmp_path, monkeypatch):
    video = _make_video(tmp_path / "a.avi", 500, [(20, 60, ["Hello my friend"])])
    monkeypatch.setattr(original_detector, "_scan_processes", lambda: 2)
    monkeypatch.setattr(original_detector, "CHUNK_MS", 5000)
    cfg = ScanConfig(roi=ROIBox(0.0, 0.70, 1.0, 1.0), detector="original")
    assert list(iter_original_segments(video, cfg, should_cancel=lambda: True)) == []


def test_darkest_image_skips_the_fade_and_loses_the_moving_background():
    text = np.zeros((20, 60), np.uint8)
    text[8:12, 20:40] = 255
    stored = original_detector._Stored(text, text, text, np.zeros((20, 60, 3), np.uint8))
    for i, brightness in enumerate((100, 180, 250, 250, 250, 120)):
        frame = np.full((20, 60, 3), 0, np.uint8)
        frame[:, 10 * i : 10 * i + 10] = 90  # moving scene
        frame[text > 0] = brightness
        stored.darken(frame, frame[:, :, 0], i * 40)
    assert (stored.darkest[text > 0] == 250).all()
    assert stored.darkest[text == 0].max() == 0
    assert (stored.bgr[text > 0] == 250).all()


def test_pipeline_reads_vietnamese_cues_from_the_darkest_image(monkeypatch):
    from vsf_core import pipeline
    from vsf_core.models import CandidateSegment

    raw, darkest = np.full((20, 60, 3), 9, np.uint8), np.zeros((20, 60, 3), np.uint8)
    cues = [CandidateSegment(i * 1000, i * 1000 + 900, raw + i, raw + i, [], darkest + i) for i in range(40)]
    monkeypatch.setattr(pipeline, "iter_original_segments", lambda **_: iter(cues))

    monkeypatch.setattr(pipeline, "static_overlay_image", lambda *_: None)

    def text_of(number: int) -> str:
        return hashlib.md5(bytes([number])).hexdigest()  # no two alike, or the pipeline would join them

    class Engine:
        def learn_overlays(self, image):
            assert image is None

        def read_cue(self, got_raw, got_darkest, min_confidence):
            number = int(got_darkest[0, 0, 0])
            assert got_raw[0, 0, 0] == number + 9
            time.sleep(0.02 if number % 3 == 0 else 0.0)  # threads finish out of order
            return [] if number == 5 else [LineRead(text_of(number), 0.99, (0, 0, 60, 20))]

    entries = pipeline.run_extraction_pipeline("x.mp4", ScanConfig(detector="original"), ocr_engine=Engine())
    expected = [(n * 1000, n * 1000 + 900, text_of(n)) for n in range(40) if n != 5]
    assert [(e.start_ms, e.end_ms, e.text) for e in entries] == expected

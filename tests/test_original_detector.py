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
from vsf_core.static_overlay import StaticOverlay

FPS = 25.0
W, H = 640, 360
FRAME_MS = 1000.0 / FPS


def _draw_line(frame: np.ndarray, text: str, baseline: int, center_x: int = W // 2, outline: int = 6) -> None:
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.8
    (tw, _), _ = cv2.getTextSize(text, font, scale, 2)
    org = (center_x - tw // 2, baseline)
    cv2.putText(frame, text, org, font, scale, (0, 0, 0), outline, cv2.LINE_AA)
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


def test_text_that_is_not_in_the_middle_is_no_subtitle(tmp_path):
    cues = [(20, 45, ["LEFT LINE"], 90), (60, 85, ["RIGHT LINE"], 540), (100, 125, ["MIDDLE"], W // 2)]
    video = _make_video(tmp_path / "a.avi", 140, cues)
    (seg,) = _scan(video)
    _assert_bounds(seg, 100, 125)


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

    monkeypatch.setattr(pipeline, "learn_static_overlay", lambda *_: None)

    def text_of(number: int) -> str:
        return hashlib.md5(bytes([number])).hexdigest()  # no two alike, or the pipeline would join them

    class Engine:
        def learn_overlays(self, image):
            assert image is None

        def read_cue(self, got_raw, got_darkest, min_confidence, *more):
            number = int(got_darkest[0, 0, 0])
            assert got_raw[0, 0, 0] == number + 9
            time.sleep(0.02 if number % 3 == 0 else 0.0)  # threads finish out of order
            return [] if number == 5 else [LineRead(text_of(number), 0.99, (0, 0, 60, 20))]

    entries = pipeline.run_extraction_pipeline("x.mp4", ScanConfig(detector="original"), ocr_engine=Engine())
    expected = [(n * 1000, n * 1000 + 900, text_of(n)) for n in range(40) if n != 5]
    assert [(e.start_ms, e.end_ms, e.text) for e in entries] == expected


MARK = np.zeros((H, W), np.uint8)
cv2.putText(MARK, "watermark of some site.example", (110, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv2.LINE_AA)


def _video_with_watermark(path: Path, n_frames: int, cues, text: str) -> Path:
    """Bright, slowly moving scene with a translucent text that never leaves; `text` is shown behind it."""
    rng = np.random.default_rng(3)
    scene = cv2.resize(rng.integers(110, 200, (3, 10, 3), dtype=np.uint8), (W * 2, H), interpolation=cv2.INTER_CUBIC)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    assert writer.isOpened()
    share = (MARK / 255.0 * 0.3)[:, :, None]
    for i in range(n_frames):
        frame = scene[:, i // 4 : i // 4 + W].copy()
        if any(first <= i < last for first, last in cues):
            _draw_line(frame, text, 335)
        writer.write(np.rint(frame * (1 - share) + 255 * share).astype(np.uint8))
    writer.release()
    return path


@pytest.mark.parametrize("gap", [2, 3, 5])
@pytest.mark.parametrize("phase", range(4))
def test_same_line_shown_twice_with_a_short_gap_gives_two_segments(tmp_path, gap, phase):
    first_end = 50 + phase
    path = _make_video(tmp_path / "v.avi", 130, [(10, first_end, ["Sorry"]), (first_end + gap, 110, ["Sorry"])])
    segs = _scan(path)
    assert len(segs) == 2
    _assert_bounds(segs[0], 10, first_end)
    _assert_bounds(segs[1], first_end + gap, 110)
    assert not segs[1].continues


@pytest.mark.parametrize("phase", range(4))
def test_gap_is_seen_when_a_watermark_is_taken_out_of_a_bright_scene(tmp_path, phase):
    first_end = 50 + phase
    path = _video_with_watermark(tmp_path / "v.avi", 130, [(10, first_end), (first_end + 3, 110)], "Sorry")
    cfg = ScanConfig(roi=ROIBox(0.0, 0.70, 1.0, 1.0), detector="original")
    ink = MARK[round(0.70 * H) :].astype(np.float32) / 255 * 0.3
    segs = list(iter_original_segments(path, cfg, overlay=StaticOverlay(np.zeros((1, 1, 3), np.uint8), ink)))
    assert len(segs) == 2
    letters = np.zeros((H, W, 3), np.uint8)
    _draw_line(letters, "Sorry", 335)
    for seg, (first, last) in zip(segs, [(10, first_end), (first_end + 3, 110)]):
        _assert_bounds(seg, first, last)
        white = letters[-seg.raw_crop_bgr.shape[0] :].min(axis=2) == 255
        assert (seg.darkest_crop_bgr[white].min(axis=1) >= 200).mean() > 0.9  # no empty frame got in


def test_watermark_alone_gives_no_segment_when_it_is_taken_out(tmp_path):
    path = _video_with_watermark(tmp_path / "v.avi", 60, [], "")
    cfg = ScanConfig(roi=ROIBox(0.0, 0.70, 1.0, 1.0), detector="original")
    ink = MARK[round(0.70 * H) :].astype(np.float32) / 255 * 0.3
    assert len(list(iter_original_segments(path, cfg))) == 1
    assert not list(iter_original_segments(path, cfg, overlay=StaticOverlay(np.zeros((1, 1, 3), np.uint8), ink)))


def test_segment_continues_when_the_letters_stay_through_a_change_of_the_scene(tmp_path):
    """A moment of a wild scene end the segment, but the text was there all the time."""
    rng = np.random.default_rng(5)
    writer = cv2.VideoWriter(str(tmp_path / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(110):
        if 50 <= i < 66:
            noise = rng.integers(0, 255, (H // 6, W // 6, 3), dtype=np.uint8)
            frame = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
        else:
            frame = np.full((H, W, 3), 70, np.uint8)
        if 10 <= i < 100:
            _draw_line(frame, "Hello my friend", 335)
        writer.write(frame)
    writer.release()
    segs = _scan(tmp_path / "v.avi")
    assert len(segs) == 2
    assert not segs[0].continues
    assert segs[1].continues


@pytest.mark.parametrize("last", range(40, 44))
@pytest.mark.parametrize("frames_without", [1, 2])
def test_line_that_goes_off_for_a_single_frame_is_another_line(tmp_path, last, frames_without):
    cues = [(20, last, [LONG_LINE]), (last + frames_without, 70, [LONG_LINE])]
    first, second = _scan(_make_video(tmp_path / "blink.avi", 90, cues))
    assert (first.end_ms, second.start_ms) == (last * 40, (last + frames_without) * 40)
    assert not second.continues


def _entries_of(monkeypatch, cues):
    """What the pipeline makes of (start_ms, end_ms, continues, text) segments."""
    from vsf_core import pipeline
    from vsf_core.models import CandidateSegment

    crop = np.zeros((20, 60, 3), np.uint8)
    segs = [CandidateSegment(a, b, crop, crop, [], crop + i, continues=c) for i, (a, b, c, *_) in enumerate(cues)]
    monkeypatch.setattr(pipeline, "iter_original_segments", lambda **_: iter(segs))
    monkeypatch.setattr(pipeline, "learn_static_overlay", lambda *_: None)

    class Engine:
        def learn_overlays(self, image):
            pass

        def read_cue(self, raw, darkest, min_confidence, *more):
            text, chinese = (*cues[int(darkest[0, 0, 0])][3:], "")[:2]
            if isinstance(chinese, str):
                chinese = LineRead(chinese, 0.99, (0, 20, 60, 40), foreign=True)
            rows = text.split("\n")
            tops = [20 * (k + 1 - len(rows)) for k in range(len(rows))]
            lines = [*(LineRead(row, 0.99, (0, top, 60, top + 20)) for row, top in zip(rows, tops)), chinese]
            return [line for line in lines if line.text]

    entries = pipeline.run_extraction_pipeline("x.mp4", ScanConfig(detector="original"), ocr_engine=Engine())
    return [(e.start_ms, e.end_ms, e.text) for e in entries]


def test_line_shown_twice_stays_two_entries(monkeypatch):
    cues = [(1000, 2000, False, "Nhận lỗi"), (2120, 3000, False, "Nhận lỗi")]
    assert _entries_of(monkeypatch, cues) == [(1000, 2000, "Nhận lỗi"), (2120, 3000, "Nhận lỗi")]


def test_pieces_of_one_line_become_one_entry(monkeypatch):
    cues = [(1000, 2000, False, "Nhận lỗi"), (2000, 2400, True, ""), (3400, 4000, True, "Nhận lỗi")]
    assert _entries_of(monkeypatch, cues) == [(1000, 4000, "Nhận lỗi")]


def test_garbled_piece_of_a_line_joins_it_but_two_clear_lines_never_do(monkeypatch):
    pieces = [(1000, 1300, False, "Kiep van ngung ty", "劫云凝聚"), (1300, 3000, True, "Kiếp vân ngưng tụ", "劫云凝聚")]
    assert _entries_of(monkeypatch, pieces) == [(1000, 3000, "Kiếp vân ngưng tụ")]
    two = [(1000, 2000, False, "Hắn đã đi rồi"), (2000, 3000, True, "Nàng đã đi rồi")]
    assert len(_entries_of(monkeypatch, two)) == 2


def test_longest_piece_decides_what_the_line_says(monkeypatch):
    cues = [(1000, 1300, False, "Khó thoát mắt mạng"), (1300, 3000, True, "Khó thoát mất mạng"), (3000, 3300, True, "Khó thoát mặt mạng")]
    assert _entries_of(monkeypatch, cues) == [(1000, 3300, "Khó thoát mất mạng")]


def test_line_that_appears_from_left_to_right_is_one_entry(monkeypatch):
    cues = [(1000, 1280, False, "Cũng khó thoát cảnh mất mạ"), (1280, 3000, True, "Cũng khó thoát cảnh mất mạng, đạo hạnh tiêu tan")]
    assert _entries_of(monkeypatch, cues) == [(1000, 3000, "Cũng khó thoát cảnh mất mạng, đạo hạnh tiêu tan")]
    spoken = [(1000, 1900, False, "Ta nói"), (1900, 3000, True, "Ta nói ngươi đi đi")]
    assert len(_entries_of(monkeypatch, spoken)) == 2


def test_equal_lines_over_different_chinese_lines_stay_two_entries(monkeypatch):
    """Both were said: the translation is the same and stays on screen, but the line below it changes."""
    said = "Muốn đi khắp tứ đại Tiên Vực"
    cues = [(1000, 2240, False, said, "想走遍四大仙域"), (2240, 3240, True, said, "走遍天下")]
    assert _entries_of(monkeypatch, cues) == [(1000, 2240, said), (2240, 3240, said)]
    unread = [cues[0], (2240, 2400, True, said, ""), (2400, 3240, True, said, "走遍天下")]
    assert _entries_of(monkeypatch, unread) == [(1000, 2400, said), (2400, 3240, said)]
    pieces = [cues[0], (2240, 3240, True, said, "想走遍四大仙城")]  # one letter read differently: still the same line
    assert _entries_of(monkeypatch, pieces) == [(1000, 3240, said)]


def test_scraps_of_one_chinese_line_do_not_cut_a_line_in_two(monkeypatch):
    """On a bright scene only a part of it can be read, not always the same one, and doubtful signs can be wrong."""
    said = "Thì ngươi không có duyên với tiên thuật này"

    def read(text: str, left: int, right: int, confidence: float = 0.99) -> LineRead:
        return LineRead(text, confidence, (left, 97, right, 195), foreign=True)

    whole = read("则你与这仙术无缘", 602, 1127)
    for before, now in [
        (read("子", 939, 1052, 0.6), whole),
        (read("无缘", 1000, 1127), whole),
        (read("则你与", 602, 800), read("术无缘", 930, 1127)),
    ]:
        for pair in ((before, now), (now, before)):
            cues = [(1000, 1500, False, said, pair[0]), (1500, 3000, True, said, pair[1])]
            assert _entries_of(monkeypatch, cues) == [(1000, 3000, said)]
    other = [(1000, 1500, False, said, read("则你与这", 602, 865)), (1500, 3000, True, said, read("无法修炼此法", 640, 1090))]
    assert len(_entries_of(monkeypatch, other)) == 2
    doubtful = (1500, 1800, True, said, read("子", 939, 1052, 0.6))
    after_it = [(1000, 1500, False, said, whole), doubtful, (1800, 3000, True, said, read("无法修炼此法", 640, 1090))]
    assert _entries_of(monkeypatch, after_it) == [(1000, 1800, said), (1800, 3000, said)]


def test_short_answer_that_joins_a_long_line_is_not_swallowed_by_it(monkeypatch):
    long = "- Bọn họ cũng đừng hòng sống sót"
    cues = [(1000, 2000, False, long), (2000, 2800, True, "- Ừ\n" + long)]
    assert _entries_of(monkeypatch, cues) == [(1000, 2800, long[2:]), (2000, 2800, "Ừ")]
    junk = [(1000, 2000, False, long), (2000, 2800, True, "x7\n" + long)]
    assert _entries_of(monkeypatch, junk) == [(1000, 2800, long)]


def test_unread_segment_with_a_gap_keeps_equal_lines_apart(monkeypatch):
    cues = [(1000, 2000, False, "Nhận lỗi"), (2000, 2400, False, ""), (2400, 4000, True, "Nhận lỗi")]
    assert len(_entries_of(monkeypatch, cues)) == 2


def _video_on_drifting_ornaments(path: Path, n_frames: int, cues, seed: int) -> Path:
    """A camera glides over a carpet whose sharp pattern passes for strokes in every single frame."""
    rng = np.random.default_rng(seed)
    carpet = np.where(rng.random((H // 6, W * 2 // 6, 1)) < 0.4, 120, 50).astype(np.uint8)
    carpet = cv2.cvtColor(cv2.resize(carpet, (W * 2, H), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    assert writer.isOpened()
    for i in range(n_frames):
        shift = np.float32([[1, 0, -0.6 * i], [0, 1, 0]])
        frame = cv2.warpAffine(carpet, shift, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for first, last, text in cues:
            if first <= i < last:
                _draw_line(frame, text, 335, outline=9)
        writer.write(frame)
    writer.release()
    return path


@pytest.mark.parametrize("seed", range(4))
def test_short_word_is_found_on_a_scene_full_of_strokes(tmp_path, seed):
    path = _video_on_drifting_ornaments(tmp_path / "carpet.avi", 60, [(25, 35, "Moi")], seed)
    word = [s for s in _scan(path) if s.start_ms < 34 * FRAME_MS and s.end_ms > 26 * FRAME_MS]
    assert word
    seg = max(word, key=lambda s: min(s.end_ms, 35 * FRAME_MS) - max(s.start_ms, 25 * FRAME_MS))
    _assert_bounds(seg, 25, 35, tol_frames=2)
    assert seg.darkest_crop_bgr.max() > 200  # the letters are in the picture that will be read


def test_what_stands_right_above_the_region_is_handed_over_with_the_segment(tmp_path):
    path = _make_video(tmp_path / "above.avi", 40, [(5, 35, ["Dong thu nhat", "Dong thu hai"])], spacing=85)
    (seg,) = _scan(path)
    height = seg.raw_crop_bgr.shape[0]
    assert height == round(0.3 * H)  # the region itself stays as chosen
    for picture in seg.above_bgr:
        assert picture.shape == (round(0.12 * H), W, 3)
        assert picture.max() > 200  # shows the upper line


def test_nothing_is_above_a_region_that_reaches_the_top(tmp_path):
    path = _make_video(tmp_path / "top.avi", 40, [(5, 35, ["Dong thu nhat"])])
    cfg = ScanConfig(roi=ROIBox(0.0, 0.0, 1.0, 1.0), detector="original")
    (seg,) = list(iter_original_segments(path, cfg))
    assert seg.above_bgr is None

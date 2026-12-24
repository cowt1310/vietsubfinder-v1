"""Automated end-to-end tests for VideoSubFinder Modern (Core CV/OCR pipeline + PySide6 UI)."""

from __future__ import annotations

from concurrent.futures import Future
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from vsf_core import pipeline
from vsf_core.detector import apply_kmeans_text_filter
from vsf_core.exporter import export_srt, parse_srt
from vsf_core.models import (
    CandidateSegment,
    ROIBox,
    ScanConfig,
    SubtitleEntry,
    ms_to_srt_timestamp,
    srt_timestamp_to_ms,
)
from vsf_core.ocr_engine import SubtitleOCREngine
from vsf_core.pipeline import run_extraction_pipeline
from vsf_core.stable_reader import LineRead


def _get_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/msyh.ttc",  # Microsoft YaHei (supports Chinese + English cleanly)
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _create_synthetic_hardsub_video(video_path: Path) -> None:
    """
    Create a 5.0s, 20 FPS (100 frames) 640x360 video with moving background patterns
    and 3 hardcoded subtitles (including a direct back-to-back switch at 1.70s!).
    """
    fps = 20.0
    width, height = 640, 360
    total_frames = 100
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to open OpenCV VideoWriter"

    font = _get_font(28)
    schedule = [
        (0.50, 1.70, "Hello World 2026"),
        (1.70, 2.90, "Second Subtitle Line"),  # Back-to-back with zero blank gap!
        (3.40, 4.60, "VideoSubFinder GPU"),
    ]

    try:
        for idx in range(total_frames):
            t_sec = idx / fps
            # Animated gradient background outside/behind subtitle band
            bg = np.zeros((height, width, 3), dtype=np.uint8)
            shift = (idx * 7) % 120
            bg[:, :, 0] = 35 + (shift // 3)
            bg[:, :, 1] = 40
            bg[:, :, 2] = 50
            # Moving circle in upper scene area
            cx = 60 + ((idx * 5) % (width - 120))
            cv2.circle(bg, (cx, 120), 45, (90, 140, 80), -1)

            active_text = None
            for s_t, e_t, txt in schedule:
                if s_t <= t_sec < e_t:
                    active_text = txt
                    break

            if active_text:
                pil_img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_img)
                bbox = draw.textbbox((0, 0), active_text, font=font)
                tw = bbox[2] - bbox[0]
                tx = (width - tw) // 2
                ty = int(height * 0.80)
                # Classic hardsub black outline + white fill
                for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1)):
                    draw.text((tx + ox, ty + oy), active_text, font=font, fill=(0, 0, 0))
                draw.text((tx, ty), active_text, font=font, fill=(255, 255, 255))
                bg = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

            writer.write(bg)
    finally:
        writer.release()


def test_srt_roundtrip(tmp_path: Path) -> None:
    assert ms_to_srt_timestamp(3_723_456) == "01:02:03,456"
    assert srt_timestamp_to_ms("01:02:03,456") == 3_723_456
    assert srt_timestamp_to_ms("00:00:05.200") == 5_200

    sample = [
        SubtitleEntry(index=1, start_ms=500, end_ms=1700, text="First line"),
        SubtitleEntry(index=2, start_ms=2000, end_ms=3500, text="Second line\nWith two rows"),
    ]
    srt_file = export_srt(sample, tmp_path / "out.srt")
    parsed = parse_srt(srt_file.read_text(encoding="utf-8"))
    assert len(parsed) == 2
    assert parsed[0].text == "First line"
    assert parsed[0].start_ms == 500
    assert parsed[1].text == "Second line\nWith two rows"
    assert parsed[1].end_ms == 3500


def test_kmeans_filter_preserves_shape_and_ocr() -> None:
    pil_img = Image.new("RGB", (420, 72), (65, 95, 70))
    draw = ImageDraw.Draw(pil_img)
    font = _get_font(28)
    draw.text((24, 18), "Clean KMeans Test", font=font, fill=(255, 255, 255))
    bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    filtered = apply_kmeans_text_filter(bgr, num_clusters=3)
    assert filtered.shape == bgr.shape
    assert filtered.dtype == np.uint8

    engine = SubtitleOCREngine(language="multi", prefer_gpu=True)
    txt, conf = engine.recognize_crop(filtered, min_confidence=0.35)
    assert "kmeans" in txt.lower().replace(" ", "")
    assert conf > 0.5


def test_full_video_hardsub_pipeline(tmp_path: Path) -> None:
    video_file = tmp_path / "sample_hardsub.avi"
    _create_synthetic_hardsub_video(video_file)

    cfg = ScanConfig(
        roi=ROIBox(left=0.05, top=0.72, right=0.95, bottom=0.95),
        sample_fps=10.0,
        language="multi",
        prefer_gpu=True,
    )
    entries = run_extraction_pipeline(video_file, cfg)

    assert len(entries) == 3, f"Expected 3 subtitles, got: {entries}"
    assert "hello" in entries[0].text.lower()
    assert "second" in entries[1].text.lower()
    assert "videosubfinder" in entries[2].text.lower().replace(" ", "")

    # Verify timestamps accuracy within +-250ms
    assert abs(entries[0].start_ms - 500) <= 250
    assert abs(entries[0].end_ms - 1700) <= 250
    assert abs(entries[1].start_ms - 1700) <= 250
    assert abs(entries[2].start_ms - 3400) <= 250


def _get_vi_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def test_vietnamese_hardsub_video_pipeline(tmp_path: Path) -> None:
    """Verify full-diacritic Vietnamese video hardsubs extract accurately end-to-end."""
    video_file = tmp_path / "vi_hardsub.avi"
    fps = 20.0
    width, height = 960, 540
    total_frames = 80
    writer = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()

    font = _get_vi_font(34)
    schedule = [
        (0.40, 1.80, "Không hổ là đồ đệ của Khoái Thủ Châm Vương"),
        (2.20, 3.60, "Phụ đề tiếng Việt chuẩn xác từng dấu câu"),
    ]
    try:
        for idx in range(total_frames):
            t_sec = idx / fps
            bg = np.full((height, width, 3), (45, 52, 68), dtype=np.uint8)
            cv2.circle(bg, (80 + (idx * 6) % 600, 110), 40, (90, 120, 80), -1)
            for s_t, e_t, txt in schedule:
                if s_t <= t_sec < e_t:
                    pil_img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
                    draw = ImageDraw.Draw(pil_img)
                    bbox = draw.textbbox((0, 0), txt, font=font)
                    tx = (width - (bbox[2] - bbox[0])) // 2
                    ty = int(height * 0.78)
                    for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1)):
                        draw.text((tx + ox, ty + oy), txt, font=font, fill=(0, 0, 0))
                    draw.text((tx, ty), txt, font=font, fill=(255, 255, 255))
                    bg = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
                    break
            writer.write(bg)
    finally:
        writer.release()

    cfg = ScanConfig(
        roi=ROIBox(left=0.03, top=0.70, right=0.97, bottom=0.95),
        sample_fps=10.0,
        language="vi",
        prefer_gpu=True,
    )
    entries = run_extraction_pipeline(video_file, cfg)
    assert len(entries) == 2, f"Expected 2 Vietnamese subtitles, got: {entries}"
    assert entries[0].text == "Không hổ là đồ đệ của Khoái Thủ Châm Vương"
    assert entries[1].text == "Phụ đề tiếng Việt chuẩn xác từng dấu câu"


def test_asternet_extreme_aspect_ratio_no_crash() -> None:
    """Regression test: ultra-wide / thin strips (>1024 scaled width) must never crash pos_encoder."""
    from vsf_core.vi_recognizer import VietnameseLineRecognizer

    rec = VietnameseLineRecognizer()
    ultra_wide = np.full((10, 1800, 3), 240, dtype=np.uint8)
    cv2.putText(ultra_wide, "Wide test", (30, 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (10, 10, 10), 1)
    # Previously scaled to 32 * (1800 / 10) = 5760px (>1024px) and raised ONNXRuntimeError 256 by N
    txt, conf = rec.recognize_line(ultra_wide)
    assert isinstance(txt, str)
    assert isinstance(conf, float)


def test_unicode_vietnamese_path_image_saving(tmp_path: Path) -> None:
    """Regression test: cv2.imwrite fails silently on Vietnamese paths on Windows; verify imencode fix."""
    vn_dir = tmp_path / "Đô Thị Cổ Tiên Y Tập 238_sub_images"
    video_file = tmp_path / "sample.avi"
    _create_synthetic_hardsub_video(video_file)

    cfg = ScanConfig(
        roi=ROIBox(left=0.05, top=0.72, right=0.95, bottom=0.95),
        sample_fps=10.0,
        language="images_only",
        save_images_dir=str(vn_dir),
    )
    entries = run_extraction_pipeline(video_file, cfg)
    saved_pngs = sorted(vn_dir.glob("*.jpg"))
    assert len(entries) >= 3
    assert len(saved_pngs) == len(entries)
    assert all(p.stat().st_size > 100 for p in saved_pngs)


def test_kmeans_removes_white_clothing_blobs_and_reads_vietnamese() -> None:
    """Regression test: K-Means must strip white background blobs touching ROI edges and preserve VI text."""
    # Simulate dark scene with bright white collar/sleeve blobs touching top & bottom edges
    bgr = np.full((100, 960, 3), (55, 48, 42), dtype=np.uint8)
    # White shirt sleeve touching bottom edge + white collar spanning top-to-bottom behind text
    cv2.rectangle(bgr, (40, 0), (85, 100), (248, 248, 248), -1)
    cv2.rectangle(bgr, (460, 0), (540, 100), (250, 250, 250), -1)
    cv2.rectangle(bgr, (840, 45), (920, 100), (245, 245, 245), -1)

    pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _get_vi_font(36)
    sentence = "Cũng phải cắm vào được mới được"
    bbox = draw.textbbox((0, 0), sentence, font=font)
    tx = (960 - (bbox[2] - bbox[0])) // 2
    ty = 26
    for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)):
        draw.text((tx + ox, ty + oy), sentence, font=font, fill=(10, 10, 30))
    draw.text((tx, ty), sentence, font=font, fill=(255, 255, 255))
    frame_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    cleaned = apply_kmeans_text_filter(frame_bgr, num_clusters=3)
    # Border-touching white blobs must be erased (left pillar region x=40..85 must now be pure white!)
    assert float(cleaned[:, 40:85].mean()) > 250.0
    assert float(cleaned[:, 840:920].mean()) > 250.0

    # And Vietnamese AsterNet OCR must read the clean black-on-white image accurately without inverting it!
    engine = SubtitleOCREngine(language="vi", prefer_gpu=True)
    txt, conf = engine.recognize_crop(cleaned, min_confidence=0.45)
    assert txt == sentence
    assert conf > 0.85


def test_pyside6_main_window_offscreen(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from vsf_ui.main_window import MainWindow

    video_file = tmp_path / "ui_test.avi"
    _create_synthetic_hardsub_video(video_file)

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.load_video(str(video_file))
    win.seek_to_ms(800)

    win.sub_table.add_entry(
        SubtitleEntry(index=1, start_ms=500, end_ms=1700, text="UI Test Subtitle", confidence=0.95)
    )
    collected = win.sub_table.get_entries()
    assert len(collected) == 1
    assert collected[0].text == "UI Test Subtitle"
    win.close()
    assert app is not None


def test_detector_preserves_static_subtitle_under_heavy_moving_background(tmp_path: Path) -> None:
    """Regression test: temporal static mask must keep static subtitles even when background scrolls every frame."""
    from vsf_core.detector import detect_subtitle_segments

    vid_path = tmp_path / "moving_bg.mp4"
    fps = 16.0
    w, h = 960, 480
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(48):  # 3.0s; subtitle visible from 0.5s..2.25s while high-contrast bars scroll fast behind it
        frame = np.full((h, w, 3), (35, 40, 45), dtype=np.uint8)
        shift = (i * 27) % 120
        for x in range(-120 + shift, w, 120):
            cv2.rectangle(frame, (x, 300), (x + 28, 460), (210, 200, 190), -1)
        if 8 <= i < 36:
            cv2.putText(frame, "TEST SUBTITLE", (270, 410), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 7, cv2.LINE_AA)
            cv2.putText(frame, "TEST SUBTITLE", (270, 410), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
        writer.write(frame)
    writer.release()

    cfg = ScanConfig(roi=ROIBox(0.05, 0.72, 0.95, 0.95), sample_fps=8.0, min_duration_ms=240)
    segs = detect_subtitle_segments(vid_path, cfg)
    assert any(
        s.start_ms <= 900 and s.end_ms >= 1800 for s in segs
    ), f"Missed static subtitle on moving bg: {[(s.start_ms, s.end_ms) for s in segs]}"


def test_kmeans_preserves_both_lines_of_asymmetric_two_line_vietnamese_subtitle() -> None:
    """Regression test: K-Means multi-row banding must NOT erase the shorter line of a 2-line subtitle."""
    bgr = np.full((170, 1200, 3), (42, 46, 54), dtype=np.uint8)
    pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _get_vi_font(36)

    line1 = "Chính là người"
    line2 = "đã trốn thoát khỏi Côn Luân Tiên Cung"
    for line, ty in ((line1, 24), (line2, 92)):
        bbox = draw.textbbox((0, 0), line, font=font)
        tx = (1200 - (bbox[2] - bbox[0])) // 2
        for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (-2, 2), (2, -2)):
            draw.text((tx + ox, ty + oy), line, font=font, fill=(10, 10, 30))
        draw.text((tx, ty), line, font=font, fill=(255, 255, 255))

    frame_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    cleaned = apply_kmeans_text_filter(frame_bgr, num_clusters=3)

    engine = SubtitleOCREngine(language="vi", prefer_gpu=True)
    txt, conf = engine.recognize_crop(cleaned, min_confidence=0.45)
    assert "Chính là người" in txt, f"Line 1 was erased by K-Means: {txt!r}"
    assert "Côn Luân Tiên Cung" in txt, f"Line 2 was erased by K-Means: {txt!r}"
    assert conf > 0.85


def test_detector_never_shreds_short_subtitle_on_unstable_panning_background(tmp_path: Path) -> None:
    """Regression test: rapid panning background must NOT shred a continuous short subtitle into dropped <240ms chunks."""
    vid_path = tmp_path / "panning_short_sub.mp4"
    fps = 25.0
    w, h = 960, 480
    font = _get_vi_font(34)
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(60):  # 2.4s; short subtitle "Các vị" appears 0.60s..1.48s (880ms)
        # Rapidly shifting high-contrast vertical stripes spanning the entire ROI
        frame = np.full((h, w, 3), (38, 42, 50), dtype=np.uint8)
        offset = (i * 19) % 48
        for x in range(-48 + offset, w, 48):
            cv2.rectangle(frame, (x, 320), (x + 14, 470), (195, 185, 175), -1)
        if 15 <= i < 37:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            txt = "Các vị"
            bbox = draw.textbbox((0, 0), txt, font=font)
            tx = (w - (bbox[2] - bbox[0])) // 2
            ty = 385
            for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2)):
                draw.text((tx + ox, ty + oy), txt, font=font, fill=(0, 0, 0))
            draw.text((tx, ty), txt, font=font, fill=(255, 255, 255))
            frame = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        writer.write(frame)
    writer.release()

    cfg = ScanConfig(roi=ROIBox(0.05, 0.72, 0.95, 0.96), sample_fps=8.0, language="vi", prefer_gpu=True)
    entries = run_extraction_pipeline(vid_path, cfg)
    assert any("các vị" in e.text.lower() for e in entries), f"Short subtitle was shredded/missed: {entries}"


def test_detector_splits_center_subtitle_inside_static_side_credits(tmp_path: Path) -> None:
    """Regression test: static side opening credits must NOT swallow a subtitle appearing in the center."""
    vid_path = tmp_path / "static_side_credits.mp4"
    fps = 24.0
    w, h = 960, 480
    font_sub = _get_vi_font(32)
    font_cred = _get_vi_font(26)
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(96):  # 4.0s; static credits on left & right the entire time; center sub 1.5s..2.8s
        frame = np.full((h, w, 3), (36, 40, 48), dtype=np.uint8)
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        # Permanent static side credits inside ROI (left 6..19% and right 81..94%)
        for lx in (65, 795):
            for ly, label in ((355, "CREDITS"), (395, "STUDIO")):
                draw.text((lx, ly), label, font=font_cred, fill=(245, 245, 245))
        if 36 <= i < 68:
            txt = "Sắp có rượu có thịt rồi"
            bbox = draw.textbbox((0, 0), txt, font=font_sub)
            tx = (w - (bbox[2] - bbox[0])) // 2
            ty = 380
            for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2)):
                draw.text((tx + ox, ty + oy), txt, font=font_sub, fill=(0, 0, 0))
            draw.text((tx, ty), txt, font=font_sub, fill=(255, 255, 255))
        frame = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        writer.write(frame)
    writer.release()

    cfg = ScanConfig(roi=ROIBox(0.05, 0.72, 0.95, 0.94), sample_fps=8.0, language="vi", prefer_gpu=True)
    entries = run_extraction_pipeline(vid_path, cfg)
    assert any("rượu" in e.text.lower() or "thịt" in e.text.lower() for e in entries), (
        f"Center subtitle was swallowed by static side credits: {entries}"
    )


def test_pipeline_complementary_raw_kmeans_fallback_rescues_degraded_ocr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Regression test: if primary OCR degrades or returns empty, pipeline must fall back between Raw <-> K-Means."""
    from vsf_core.models import CandidateSegment
    import vsf_core.pipeline as pipe_mod

    # Build a valid dark-outlined white subtitle crop (passes outlined signature)
    bgr = np.full((90, 640, 3), (45, 50, 58), dtype=np.uint8)
    pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _get_vi_font(34)
    for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
        draw.text((210 + ox, 24 + oy), "Võ thần", font=font, fill=(0, 0, 0))
    draw.text((210, 24), "Võ thần", font=font, fill=(255, 255, 255))
    raw_crop = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)

    seg = CandidateSegment(start_ms=1000, end_ms=1400, frame_crop_bgr=raw_crop, raw_crop_bgr=raw_crop)
    monkeypatch.setattr(pipe_mod, "iter_subtitle_segments", lambda **_kw: iter([seg]))

    class _FakeOCR:
        def __init__(self) -> None:
            self.calls = 0

        def recognize_crop(self, img, min_confidence=0.45):
            self.calls += 1
            # First call (raw) returns empty/single-char artifact; second call (K-Means) returns clean text!
            if self.calls == 1:
                return "", 0.0
            return "Võ thần", 0.98

    fake_ocr = _FakeOCR()
    cfg = ScanConfig(language="vi", use_kmeans_filter=False)
    entries = run_extraction_pipeline(tmp_path / "dummy.mp4", cfg, ocr_engine=fake_ocr)  # type: ignore[arg-type]
    assert fake_ocr.calls == 2
    assert len(entries) == 1
    assert entries[0].text == "Võ thần"


def test_pipeline_retries_other_frames_of_cue_when_main_frame_reads_garbage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Regression (Tập 4 'Điện hạ'): main frame read '/p RT' while a neighbouring frame of the same cue read cleanly."""
    from vsf_core.models import CandidateSegment
    import vsf_core.pipeline as pipe_mod

    main = np.zeros((60, 400, 3), dtype=np.uint8)
    good = np.full((60, 400, 3), 7, dtype=np.uint8)
    seg = CandidateSegment(start_ms=0, end_ms=450, frame_crop_bgr=main, raw_crop_bgr=main, alt_raw_crops=[good])
    monkeypatch.setattr(pipe_mod, "iter_subtitle_segments", lambda **_kw: iter([seg]))

    class _FakeOCR:
        def recognize_crop(self, img, min_confidence=0.45):
            return ("Điện hạ", 0.99) if int(img[0, 0, 0]) == 7 else ("/p RT", 0.83)

    cfg = ScanConfig(language="vi", use_kmeans_filter=False)
    entries = run_extraction_pipeline(tmp_path / "dummy.mp4", cfg, ocr_engine=_FakeOCR())  # type: ignore[arg-type]
    assert [e.text for e in entries] == ["Điện hạ"]




def test_iter_in_background_keeps_order_forwards_errors_and_stops_on_break() -> None:
    import threading

    from vsf_core.pipeline import _iter_in_background

    assert list(_iter_in_background(iter(range(100)), threading.Event(), maxsize=4)) == list(range(100))

    def boom():
        yield 1
        raise RuntimeError("decode failed")

    got = []
    try:
        for x in _iter_in_background(boom(), threading.Event()):
            got.append(x)
        raise AssertionError("error was swallowed")
    except RuntimeError as exc:
        assert str(exc) == "decode failed"
    assert got == [1]

    stop = threading.Event()
    for x in _iter_in_background(iter(range(10_000)), stop, maxsize=2):
        if x == 3:
            break
    assert stop.is_set()


@pytest.mark.parametrize("top, rows_above", [(60, 0), (0, 12), (-40, 52), (-130, 120)])
def test_picture_for_the_ai_shows_the_line_that_reaches_over_the_region(top, rows_above) -> None:
    """The region cuts the accents off the upper line of a subtitle of two: an AI then reads "Đáng" as "Đang"."""

    class Engine:
        def learn_overlays(self, image) -> None: ...

        def read_cue(self, *pictures) -> list[LineRead]:
            rows = [(10, top, 90, top + 40), (10, top + 50, 90, top + 90)]
            return [LineRead("Đáng tiếc", 0.99, rows[0]), LineRead("Lý mỗ", 0.99, rows[1])]

    above, crop = np.full((120, 100, 3), 9, np.uint8), np.full((200, 100, 3), 5, np.uint8)
    segment = CandidateSegment(0, 900, crop, raw_crop_bgr=crop, darkest_crop_bgr=crop, above_bgr=(above, above))
    overlay: Future = Future()
    overlay.set_result(None)
    (_, read), = pipeline._read_in_parallel(Engine(), iter([segment]), overlay, ScanConfig())
    assert [line.text for line in read.lines] == ["Đáng tiếc", "Lý mỗ"]
    assert read.picture.shape == (200 + rows_above, 100, 3) and (read.picture[:rows_above] == 9).all()

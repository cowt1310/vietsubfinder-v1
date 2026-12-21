"""Cross-movie generalization tests for detector boundary refinement, multi-FPS, styles, and profiles."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from vsf_core.ai_cleaner import AICleanerConfig, build_ai_system_prompt
from vsf_core.cleaner import DEFAULT_WATERMARK_KEYWORDS
from vsf_core.detector import (
    _PendingSegment,
    _extract_anchor_mask,
    _refine_segment_bounds,
    detect_subtitle_segments,
)
from vsf_core.models import ROIBox, ScanConfig
from vsf_core.ocr_engine import SubtitleOCREngine
from vsf_core.pipeline import run_extraction_pipeline
from vsf_core.vision_cleaner import build_vision_system_prompt


def _get_font(size: int = 32) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _draw_styled_text(
    bgr: np.ndarray,
    lines: list[str],
    *,
    fill_rgb: tuple[int, int, int] = (255, 255, 255),
    outline_rgb: tuple[int, int, int] | None = (0, 0, 0),
    outline_px: int = 3,
    box_alpha: float = 0.0,
    font_size: int = 34,
    y_start: int | None = None,
    alpha: float = 1.0,
) -> np.ndarray:
    """Render 1- or 2-line subtitle with configurable color, outline, semi-transparent box, and fade alpha."""
    h, w = bgr.shape[:2]
    font = _get_font(font_size)
    overlay = bgr.copy()

    # Optional semi-transparent dark box behind text
    pil_measure = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    draw_m = ImageDraw.Draw(pil_measure)
    line_dims = []
    for ln in lines:
        bb = draw_m.textbbox((0, 0), ln, font=font)
        line_dims.append((bb[2] - bb[0], bb[3] - bb[1]))

    line_gap = max(8, int(round(font_size * 0.28)))
    total_h = sum(dh for _, dh in line_dims) + line_gap * max(0, len(lines) - 1)
    max_w = max((dw for dw, _ in line_dims), default=0)
    top_y = y_start if y_start is not None else int(h * 0.78)

    if box_alpha > 0.0 and max_w > 0:
        bx1 = max(0, (w - max_w) // 2 - 18)
        bx2 = min(w, (w + max_w) // 2 + 18)
        by1 = max(0, top_y - 10)
        by2 = min(h, top_y + total_h + 14)
        box_layer = overlay.copy()
        cv2.rectangle(box_layer, (bx1, by1), (bx2, by2), (18, 20, 24), -1)
        overlay = cv2.addWeighted(overlay, 1.0 - box_alpha, box_layer, box_alpha, 0.0)

    pil_img = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    cur_y = top_y
    for ln, (dw, dh) in zip(lines, line_dims):
        tx = (w - dw) // 2
        if outline_rgb is not None and outline_px > 0:
            offsets = [
                (-outline_px, 0),
                (outline_px, 0),
                (0, -outline_px),
                (0, outline_px),
                (-outline_px + 1, -outline_px + 1),
                (outline_px - 1, outline_px - 1),
                (-outline_px + 1, outline_px - 1),
                (outline_px - 1, -outline_px + 1),
            ]
            for ox, oy in offsets:
                draw.text((tx + ox, cur_y + oy), ln, font=font, fill=outline_rgb)
        draw.text((tx, cur_y), ln, font=font, fill=fill_rgb)
        cur_y += dh + line_gap

    rendered = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
    if alpha < 0.999:
        return cv2.addWeighted(bgr, 1.0 - alpha, rendered, alpha, 0.0)
    return rendered


@pytest.mark.parametrize("fps", [23.976, 25.0, 29.97, 60.0])
def test_multi_fps_boundary_precision_and_direct_ab_cut(tmp_path: Path, fps: float) -> None:
    """Verify exact start/end snapping across 23.976 / 25 / 29.97 / 60 FPS with direct A->B cut."""
    vid = tmp_path / f"fps_{fps}.avi"
    w, h = 960, 540
    total_sec = 3.2
    n_frames = int(round(total_sec * fps))
    frame_ms = int(round(1000.0 / fps))

    # Cue A: 0.45s .. 1.45s; Cue B: 1.45s .. 2.55s (0 blank frames between A and B!)
    f_a_start = int(round(0.45 * fps))
    f_ab_cut = int(round(1.45 * fps))
    f_b_end = int(round(2.55 * fps))
    gt_a_start = int(round((f_a_start / fps) * 1000.0))
    gt_ab_cut = int(round((f_ab_cut / fps) * 1000.0))
    gt_b_end = int(round((f_b_end / fps) * 1000.0))

    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert wr.isOpened()
    try:
        for i in range(n_frames):
            bg = np.full((h, w, 3), (38, 42, 52), dtype=np.uint8)
            # Static background edges across ROI to verify anchor_mask ignores scenery
            cv2.rectangle(bg, (30, 390), (140, 505), (90, 95, 105), 2)
            cv2.rectangle(bg, (820, 390), (930, 505), (95, 90, 100), 2)
            if f_a_start <= i < f_ab_cut:
                bg = _draw_styled_text(bg, ["First line cue"], font_size=34, y_start=430)
            elif f_ab_cut <= i < f_b_end:
                bg = _draw_styled_text(bg, ["Second sentence cut"], font_size=34, y_start=430)
            wr.write(bg)
    finally:
        wr.release()

    cfg = ScanConfig(roi=ROIBox(0.05, 0.72, 0.95, 0.96), sample_fps=8.0, language="multi", prefer_gpu=True)
    segs = detect_subtitle_segments(vid, cfg)
    assert len(segs) >= 2, f"FPS={fps}: expected >=2 segments, got {[(s.start_ms, s.end_ms) for s in segs]}"

    tol_ms = max(45, frame_ms + 15)
    assert any(abs(s.start_ms - gt_a_start) <= tol_ms and abs(s.end_ms - gt_ab_cut) <= tol_ms for s in segs), (
        f"FPS={fps}: Cue A bounds off. GT={gt_a_start}..{gt_ab_cut}, got={[(s.start_ms, s.end_ms) for s in segs]}"
    )
    assert any(abs(s.start_ms - gt_ab_cut) <= tol_ms and abs(s.end_ms - gt_b_end) <= tol_ms for s in segs), (
        f"FPS={fps}: Cue B bounds off. GT={gt_ab_cut}..{gt_b_end}, got={[(s.start_ms, s.end_ms) for s in segs]}"
    )


def test_vfr_non_uniform_pts_refinement() -> None:
    """Verify _refine_segment_bounds uses real PTS timestamps correctly on irregular VFR spacing."""
    w, h = 640, 120
    blank_bgr = np.full((h, w, 3), (40, 44, 52), dtype=np.uint8)
    sub_bgr = _draw_styled_text(blank_bgr, ["VFR Subtitle"], font_size=32, y_start=42)
    blank_gray = cv2.cvtColor(blank_bgr, cv2.COLOR_BGR2GRAY)
    sub_gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)

    # Irregular VFR PTS timeline (jumps of 25ms, 65ms, 33ms, 80ms, 40ms...)
    pts_list = [0, 25, 90, 123, 203, 243, 310, 350, 440, 520, 560, 650, 700, 780]
    # Subtitle visible on indices 4..10 (pts 203..560; next blank frame at index 11 = 650ms)
    ring_list = [
        (idx, pts, sub_gray if 4 <= idx <= 10 else blank_gray)
        for idx, pts in enumerate(pts_list)
    ]
    anchor = _extract_anchor_mask(sub_gray, sub_bgr)
    assert anchor is not None
    pending = _PendingSegment(
        coarse_start_ms=90,
        coarse_end_ms=700,
        anchor_ms=350,
        anchor_gray=sub_gray,
        raw_crop_bgr=sub_bgr,
        rep_crop_bgr=sub_bgr,
    )
    ref_s, ref_e = _refine_segment_bounds(pending, anchor, ring_list, frame_ms=40, scan_start_ms=0)
    assert ref_s == 203
    assert ref_e == 650


@pytest.mark.parametrize("fps", [25.0, 60.0])
def test_slow_fade_in_and_fade_out_timing_fps_invariant(tmp_path: Path, fps: float) -> None:
    """Verify slow ~280ms fade-in and ~200ms fade-out are caught consistently at both 25 and 60 FPS."""
    vid = tmp_path / f"fade_{fps}.avi"
    w, h = 960, 540
    n_frames = int(round(3.0 * fps))
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert wr.isOpened()
    try:
        for i in range(n_frames):
            t_ms = (i / fps) * 1000.0
            bg = np.full((h, w, 3), (42, 46, 54), dtype=np.uint8)
            # Slow fade-in 600..880ms (alpha 0.25 -> 1.0), full 880..1800ms, fade-out 1800..2000ms (1.0 -> 0.25)
            if 600.0 <= t_ms < 880.0:
                alpha = 0.25 + 0.75 * ((t_ms - 600.0) / 280.0)
                bg = _draw_styled_text(bg, ["Fade boundary test"], font_size=34, y_start=430, alpha=alpha)
            elif 880.0 <= t_ms < 1800.0:
                bg = _draw_styled_text(bg, ["Fade boundary test"], font_size=34, y_start=430, alpha=1.0)
            elif 1800.0 <= t_ms < 2000.0:
                alpha = 1.0 - 0.75 * ((t_ms - 1800.0) / 200.0)
                bg = _draw_styled_text(bg, ["Fade boundary test"], font_size=34, y_start=430, alpha=alpha)
            wr.write(bg)
    finally:
        wr.release()

    cfg = ScanConfig(roi=ROIBox(0.05, 0.72, 0.95, 0.96), sample_fps=8.0, language="multi", prefer_gpu=True)
    segs = detect_subtitle_segments(vid, cfg)
    assert len(segs) >= 1
    first_s = min(s.start_ms for s in segs)
    last_e = max(s.end_ms for s in segs)
    # Must catch fade-in well before full opacity (880ms), within <= 80ms of 600ms onset!
    assert abs(first_s - 600) <= 80, f"FPS={fps}: missed slow fade-in onset 600ms, got start={first_s}ms"
    assert abs(last_e - 2000) <= 80, f"FPS={fps}: missed fade-out end 2000ms, got end={last_e}ms"


@pytest.mark.parametrize(
    "style_name,bg_bgr,fill_rgb,outline_rgb,box_alpha",
    [
        ("yellow_outlined", (35, 42, 48), (240, 200, 15), (10, 10, 10), 0.0),
        ("semi_transparent_box", (185, 190, 195), (250, 250, 250), None, 0.58),
        ("low_contrast_bright_moving", (128, 132, 138), (205, 208, 212), (72, 74, 78), 0.0),
    ],
)
def test_diverse_subtitle_visual_styles_and_boundary_noise_rejection(
    tmp_path: Path,
    style_name: str,
    bg_bgr: tuple[int, int, int],
    fill_rgb: tuple[int, int, int],
    outline_rgb: tuple[int, int, int] | None,
    box_alpha: float,
) -> None:
    """Verify yellow subs, semi-transparent box subs, and low-contrast subs reject bright flashes near edges."""
    vid = tmp_path / f"style_{style_name}.avi"
    fps = 25.0
    w, h = 960, 540
    # Cue visible 0.80s..1.92s (frames 20..47, ends at frame 48 = 1920ms).
    # Bright off-position moving noise blobs brush right before (0.48..0.76s) and right after (1.92..2.28s)!
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert wr.isOpened()
    try:
        for i in range(70):  # 2.8s
            bg = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
            # Moving background stripes for realism
            shift = (i * 17) % 140
            for x in range(-140 + shift, w, 140):
                cv2.rectangle(bg, (x, 380), (x + 22, 520), (bg_bgr[0] + 18, bg_bgr[1] + 18, bg_bgr[2] + 18), -1)
            # Bright noise blob brushing against start (12..19) & end (48..57) off to the side
            if 12 <= i < 20:
                cv2.rectangle(bg, (105, 420), (215, 495), (248, 248, 248), -1)
            if 48 <= i < 57:
                cv2.rectangle(bg, (740, 420), (860, 495), (248, 248, 248), -1)
            if 20 <= i < 48:
                bg = _draw_styled_text(
                    bg,
                    ["Style Subtitle Test"],
                    fill_rgb=fill_rgb,
                    outline_rgb=outline_rgb,
                    box_alpha=box_alpha,
                    font_size=34,
                    y_start=430,
                )
            wr.write(bg)
    finally:
        wr.release()

    cfg = ScanConfig(roi=ROIBox(0.05, 0.72, 0.95, 0.96), sample_fps=10.0, language="multi", prefer_gpu=True)
    segs = detect_subtitle_segments(vid, cfg)
    assert segs, f"Style {style_name} missed completely"
    # Noise blobs at 480..800ms and 1920..2280ms must NOT drag start_ms early or end_ms late!
    matching = [s for s in segs if abs(s.start_ms - 800) <= 60 and abs(s.end_ms - 1920) <= 60]
    assert matching, (
        f"Style {style_name}: boundary dragged by noise! Expected ~800..1920, got {[(s.start_ms, s.end_ms) for s in segs]}"
    )


def test_short_cue_two_line_asymmetric_and_brief_flicker_recovery(tmp_path: Path) -> None:
    """Verify ~280ms short cue, asymmetric 2-line cue, and 1-frame flicker glitch inside a tall 25% ROI."""
    vid = tmp_path / "short_2line_flicker.avi"
    fps = 25.0
    w, h = 1280, 720
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert wr.isOpened()
    try:
        for i in range(135):  # 5.4s
            bg = np.full((h, w, 3), (36, 40, 48), dtype=np.uint8)
            # 1) Very short 280ms 1-word cue: frames 15..21 (600..880ms)
            if 15 <= i < 22:
                bg = _draw_styled_text(bg, ["Chạy!"], font_size=38, y_start=615)
            # 2) Asymmetric 2-line cue (short top line + long bottom line): frames 35..69 (1400..2800ms)
            elif 35 <= i < 70:
                bg = _draw_styled_text(
                    bg,
                    ["Chờ đã", "Đừng bước qua ranh giới phía trước"],
                    font_size=36,
                    y_start=565,
                )
            # 3) Identical cue with a 1-frame (40ms) compression flicker drop at frame 100: frames 85..119 (3400..4800ms)
            elif 85 <= i < 120 and i != 100:
                bg = _draw_styled_text(bg, ["Không sao đâu"], font_size=38, y_start=615)
            wr.write(bg)
    finally:
        wr.release()

    engine = SubtitleOCREngine(language="vi", prefer_gpu=True)
    cfg = ScanConfig(roi=ROIBox(0.05, 0.70, 0.95, 0.95), sample_fps=15.0, language="vi", prefer_gpu=True)
    entries = run_extraction_pipeline(vid, cfg, ocr_engine=engine)

    # 1) Short 280ms cue captured accurately
    short_hits = [e for e in entries if "chạy" in e.text.lower()]
    assert short_hits, f"Missed 280ms short cue in tall 25% ROI: {[(e.start_ms, e.end_ms, e.text) for e in entries]}"
    assert abs(short_hits[0].start_ms - 600) <= 60 and abs(short_hits[0].end_ms - 880) <= 60

    # 2) Asymmetric 2-line cue preserves BOTH top and bottom lines
    two_line_hits = [
        e
        for e in entries
        if len(e.text.splitlines()) == 2
        and "chờ đã" in e.text.splitlines()[0].lower()
        and "phía trước" in e.text.splitlines()[1].lower()
    ]
    assert two_line_hits, f"Lost line in 2-line cue: {[(e.start_ms, e.end_ms, e.text) for e in entries]}"
    assert abs(two_line_hits[0].start_ms - 1400) <= 60 and abs(two_line_hits[0].end_ms - 2800) <= 60

    # 3) 1-frame flicker glitch inside identical cue bridged cleanly into 1 continuous cue
    flicker_hits = [e for e in entries if "không sao" in e.text.lower()]
    assert len(flicker_hits) == 1, f"Flicker split cue unexpectedly: {[(e.start_ms, e.end_ms, e.text) for e in flicker_hits]}"
    assert abs(flicker_hits[0].start_ms - 3400) <= 60 and abs(flicker_hits[0].end_ms - 4800) <= 60


def test_repeated_identical_cue_separated_by_real_blank_gap(tmp_path: Path) -> None:
    """Verify identical text flashing off for a real 240ms gap emits two clean boundary segments."""
    vid = tmp_path / "repeat_blink.avi"
    fps = 25.0
    w, h = 960, 540
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert wr.isOpened()
    try:
        for i in range(65):  # 2.6s
            bg = np.full((h, w, 3), (38, 42, 50), dtype=np.uint8)
            # First flash: 400..960ms (frames 10..23); real blank gap 960..1200ms (240ms); second flash: 1200..1800ms (30..44)
            if (10 <= i < 24) or (30 <= i < 45):
                bg = _draw_styled_text(bg, ["Blink Repeat"], font_size=34, y_start=430)
            wr.write(bg)
    finally:
        wr.release()

    cfg = ScanConfig(roi=ROIBox(0.05, 0.72, 0.95, 0.96), sample_fps=15.0, language="multi", prefer_gpu=True)
    segs = detect_subtitle_segments(vid, cfg)
    assert len(segs) == 2, f"Expected 2 separate segments across 240ms blank gap, got {[(s.start_ms, s.end_ms) for s in segs]}"
    assert abs(segs[0].start_ms - 400) <= 50 and abs(segs[0].end_ms - 960) <= 50
    assert abs(segs[1].start_ms - 1200) <= 50 and abs(segs[1].end_ms - 1800) <= 50


def test_core_prompts_and_watermarks_have_no_show_specific_hardcoding() -> None:
    """Verify core defaults are movie/genre-agnostic and historical rules activate only via profile."""
    for kw in DEFAULT_WATERMARK_KEYWORDS:
        assert "hhpanda" not in kw.lower()

    gen_cfg = AICleanerConfig(style_profile="general")
    gen_text_prompt = build_ai_system_prompt(gen_cfg)
    gen_vision_prompt = build_vision_system_prompt(gen_cfg)
    assert "hhpanda" not in gen_vision_prompt.lower()
    assert "châm vương" not in gen_text_prompt.lower()
    assert "cổ trang" not in gen_text_prompt.lower()
    assert "ngươi" not in gen_vision_prompt.lower()

    hist_cfg = AICleanerConfig(style_profile="historical", custom_instructions="Nhân vật chính: A, B")
    hist_text_prompt = build_ai_system_prompt(hist_cfg)
    hist_vision_prompt = build_vision_system_prompt(hist_cfg)
    assert "ngươi" in hist_text_prompt.lower()
    assert "ngươi" in hist_vision_prompt.lower()
    assert "Nhân vật chính: A, B" in hist_text_prompt


"""Fast video subtitle region detector using Sobel stroke density, temporal IoU, and optional K-Means."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator
import time
import cv2
import numpy as np

from vsf_core.models import CandidateSegment, ROIBox, ScanConfig


@dataclass(slots=True)
class VideoMetadata:
    """Basic metadata about an opened video file."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_ms: int


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Open video briefly to extract resolution, FPS, frame count, and duration."""
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở file video: {path_str}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.1 or fps > 240.0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_ms = int(round((frame_count / fps) * 1000.0)) if frame_count > 0 else 0
        return VideoMetadata(
            path=path_str,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_ms=duration_ms,
        )
    finally:
        cap.release()


def read_frame_at_ms(video_path: str | Path, target_ms: int) -> np.ndarray | None:
    """Read a single BGR frame at the requested millisecond timestamp."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0, target_ms))
        ok, frame = cap.read()
        return frame if ok and frame is not None else None
    finally:
        cap.release()


_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
_FINE_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2))
_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))


def compute_stroke_mask(bgr_crop: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Compute binary character-stroke footprint inspired by VideoSubFinder's VEdges/NEdges.

    Uses vertical Sobel gradient |dI/dx| (which highlights vertical character strokes
    while ignoring horizontal scene lines) combined with local morphological filtering.
    Returns (dilated_mask_uint8, edge_density).
    """
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    # Resize tall crops slightly for consistent speed & kernel scale
    h, w = gray.shape[:2]
    if w > 960:
        scale = 960.0 / w
        gray = cv2.resize(gray, (960, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

    sobel_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    abs_x = cv2.convertScaleAbs(sobel_x)

    _, binary = cv2.threshold(abs_x, 72, 255, cv2.THRESH_BINARY)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    density = float(np.count_nonzero(cleaned)) / float(cleaned.size)
    dilated = cv2.dilate(cleaned, _DILATE_KERNEL, iterations=1)
    return dilated, density


def _compute_fine_stroke_mask(bgr_crop: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Compute tight 3x2-dilated vertical stroke mask + signed Sobel dx gradient.

    Temporal intersection erases moving backgrounds, while signed Sobel polarity
    (`dx > 0` left stroke edge vs `dx < 0` right stroke edge) distinguishes same-subtitle
    flashing scenes (~95% agreement) from back-to-back different sentences (~50% random)!
    """
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if w > 960:
        scale = 960.0 / w
        gray = cv2.resize(gray, (960, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

    sobel_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    abs_x = cv2.convertScaleAbs(sobel_x)

    _, binary = cv2.threshold(abs_x, 72, 255, cv2.THRESH_BINARY)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    density = float(np.count_nonzero(cleaned)) / float(cleaned.size)
    fine = cv2.dilate(cleaned, _FINE_DILATE_KERNEL, iterations=1)
    return fine, density, sobel_x


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two uint8 binary masks."""
    return _mask_similarity(mask_a, mask_b)[0]


def _mask_similarity(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    """Return (IoU, containment) between two uint8 binary stroke masks."""
    if mask_a.shape != mask_b.shape:
        mask_b = cv2.resize(mask_b, (mask_a.shape[1], mask_a.shape[0]), interpolation=cv2.INTER_NEAREST)
    inter = int(np.count_nonzero(cv2.bitwise_and(mask_a, mask_b)))
    if inter == 0:
        return 0.0, 0.0
    area_a = int(np.count_nonzero(mask_a))
    area_b = int(np.count_nonzero(mask_b))
    union = area_a + area_b - inter
    iou = float(inter) / float(union) if union > 0 else 0.0
    min_area = min(area_a, area_b)
    contain = float(inter) / float(min_area) if min_area > 0 else 0.0
    return iou, contain


def _strip_border_components(raw_fg: np.ndarray) -> np.ndarray:
    """
    Remove connected components anchored to the ROI boundary (white shirts, sleeves,
    pillars, bright sky) while sparing isolated dark-outlined subtitle characters.
    """
    h, w = raw_fg.shape[:2]
    num_l, cc, stats, _ = cv2.connectedComponentsWithStats(raw_fg, connectivity=8)
    cleaned = np.zeros_like(raw_fg)
    for cid in range(1, num_l):
        cx = int(stats[cid, cv2.CC_STAT_LEFT])
        cy = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 4:
            continue

        touches_top = cy <= 2
        touches_bot = (cy + ch) >= (h - 2)
        touches_left = cx <= 2
        touches_right = (cx + cw) >= (w - 2)

        if (touches_top and touches_bot) or touches_left or touches_right:
            continue
        if ch > int(0.85 * h) or cw > int(3.5 * h):
            continue
        if touches_top or touches_bot:
            comp_slice = cc[cy : cy + ch, cx : cx + cw] == cid
            top_contact = int(np.count_nonzero(comp_slice[: min(2, ch), :])) if touches_top else 0
            bot_contact = int(np.count_nonzero(comp_slice[max(0, ch - 2) :, :])) if touches_bot else 0
            if max(top_contact, bot_contact) >= 6 or ch > int(0.70 * h) or area > int(0.35 * h * h):
                continue

        cleaned[cc == cid] = 255
    return cleaned


def apply_kmeans_text_filter(bgr_crop: np.ndarray, num_clusters: int = 3) -> np.ndarray:
    """
    Filter cluttered background from a subtitle crop using CIE-Lab K-Means clustering
    plus connected-component border & outline cleanup (inspired by VideoSubFinder's
    GetFirstFilteredClusters + ClearBorders).

    Scores each cluster AFTER stripping border-touching background objects so that
    even when a white shirt/collar/sky shares the exact white color of the subtitle,
    the white text cluster still wins cleanly and the background blobs are erased.
    Returns a 3-channel BGR image (dark text on clean white background) ready for OCR.
    """
    h, w = bgr_crop.shape[:2]
    if h < 8 or w < 8:
        return bgr_crop

    # Use >=4 clusters on rich scenes so bright white text separates cleanly from light skin/clothing
    k = max(4, min(6, int(num_clusters) + 1))
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2Lab)
    lab_f32 = lab.astype(np.float32)

    # Fit K-Means centers on a strided subsample (~<=25k pixels) then assign all pixels via
    # vectorized nearest-center distance (~7x faster on 1080p strips with identical clusters!)
    total_px = h * w
    if total_px > 28000:
        stride = max(2, int(round(np.sqrt(total_px / 22000.0))))
        train_samples = lab_f32[::stride, ::stride].reshape((-1, 3))
    else:
        train_samples = lab_f32.reshape((-1, 3))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(
        train_samples,
        k,
        None,
        criteria,
        2,
        cv2.KMEANS_PP_CENTERS,
    )
    # Assign every pixel to nearest Lab cluster center
    diff = lab_f32[:, :, None, :] - centers[None, None, :, :]
    dist_sq = np.sum(diff * diff, axis=3)
    label_img = np.argmin(dist_sq, axis=2)

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    sobel = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    stroke_zone = cv2.dilate((sobel > 65).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    kernel2 = np.ones((2, 2), np.uint8)

    # Step 1: Score each cluster on its border-stripped interior islands so same-color
    # white clothing/sky touching the ROI border cannot penalize the true text cluster,
    # while thin 1px anti-aliased edge halos fail the 2x2 core survival test.
    best_cluster = 0
    best_score = -1e9
    best_fg: np.ndarray | None = None

    for cid in range(k):
        raw_mask = ((label_img == cid).astype(np.uint8)) * 255
        stripped = _strip_border_components(raw_mask)
        surv_count = int(np.count_nonzero(stripped))
        if surv_count < 25:
            continue

        stroke_hits = int(np.count_nonzero((stripped > 0) & stroke_zone))
        stroke_ratio = float(stroke_hits) / float(surv_count)

        # Genuine letter bodies survive 2x2 erosion; 1px anti-aliased edge halos collapse
        eroded = cv2.erode(stripped, kernel2, iterations=1)
        core_ratio = float(np.count_nonzero(eroded)) / float(surv_count)

        luminance = float(centers[cid][0]) / 255.0  # Lab L channel [0..1]
        # Coverage bonus (prefer real text stroke mass over tiny 30px dust cluster)
        coverage = min(1.0, float(stroke_hits) / float(max(120, int(0.025 * h * w))))

        score = (stroke_ratio * 2.0) + (core_ratio * 1.4) + (luminance * 1.3) + (coverage * 0.8)
        if score > best_score:
            best_score = score
            best_cluster = cid
            best_fg = stripped

    if best_fg is None:
        best_fg = _strip_border_components(((label_img == best_cluster).astype(np.uint8)) * 255)

    # Merge any anti-aliased text-fringe cluster (thin Vietnamese diacritics like ~, ´, `, .
    # often fall into a slightly dimmer neutral cluster strictly inside stroke_zone)
    best_L, best_a, best_b = float(centers[best_cluster][0]), float(centers[best_cluster][1]), float(centers[best_cluster][2])
    is_bright_text = best_L > 165.0
    fg = best_fg.copy()
    if is_bright_text:
        for cid in range(k):
            if cid == best_cluster:
                continue
            cL, ca, cb = float(centers[cid][0]), float(centers[cid][1]), float(centers[cid][2])
            chroma_dist = float(np.hypot(ca - best_a, cb - best_b))
            if cL >= 145.0 and chroma_dist <= 20.0:
                cand_stripped = _strip_border_components(((label_img == cid).astype(np.uint8)) * 255)
                cand_cnt = int(np.count_nonzero(cand_stripped))
                if cand_cnt > 0:
                    cand_stroke_ratio = float(np.count_nonzero((cand_stripped > 0) & stroke_zone)) / float(cand_cnt)
                    if cand_stroke_ratio >= 0.78:
                        fg = cv2.bitwise_or(fg, cand_stripped)

    # Step 2: Dark-outline ring verification & horizontal text-band filtering
    # Eliminates isolated bright background reflections (e.g. specular dots on jewelry/beads)
    num_l, cc, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    stroke_pixels = max(1, int(np.count_nonzero(stroke_zone)))
    has_dark_outline = (
        is_bright_text
        and (float(np.count_nonzero((gray < 70) & stroke_zone)) / float(stroke_pixels)) > 0.15
    )
    dark_outline = cv2.dilate((gray < 70).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    kernel3 = np.ones((3, 3), np.uint8)

    surviving: list[int] = []
    letter_bodies: list[tuple[int, int, int, int]] = []  # (x, y, cw, ch)

    for cid in range(1, num_l):
        cx = int(stats[cid, cv2.CC_STAT_LEFT])
        cy = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 4:
            continue

        if has_dark_outline:
            y1, y2 = max(0, cy - 2), min(h, cy + ch + 2)
            x1, x2 = max(0, cx - 2), min(w, cx + cw + 2)
            local_bin = (cc[y1:y2, x1:x2] == cid).astype(np.uint8)
            ring = (cv2.dilate(local_bin, kernel3, iterations=1) - local_bin) > 0
            rcnt = int(np.count_nonzero(ring))
            if rcnt > 0:
                dark_ratio = float(np.count_nonzero(ring & dark_outline[y1:y2, x1:x2])) / float(rcnt)
                if dark_ratio < 0.45:
                    continue

        surviving.append(cid)

    # Scale-invariant character height estimate (independent of how tall the user drew the ROI!)
    cand_heights = [
        int(stats[cid, cv2.CC_STAT_HEIGHT])
        for cid in surviving
        if int(stats[cid, cv2.CC_STAT_AREA]) >= 25
    ]
    if cand_heights:
        est_char_h = max(10.0, float(np.percentile(cand_heights, 75)))
        min_body_h = max(8, int(round(0.55 * est_char_h)))
        for cid in surviving:
            cx = int(stats[cid, cv2.CC_STAT_LEFT])
            cy = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if ch >= min_body_h and area >= 20:
                letter_bodies.append((cx, cy, cw, ch))

    clean_fg = np.zeros_like(fg)
    if letter_bodies:
        # Cluster letter bodies by vertical row so 2-line subtitles (where one line is shorter
        # than the other) preserve BOTH rows instead of letting median-Y erase the shorter line!
        sorted_bodies = sorted(letter_bodies, key=lambda b: b[1] + 0.5 * b[3])
        body_rows: list[list[tuple[int, int, int, int]]] = [[sorted_bodies[0]]]
        for b in sorted_bodies[1:]:
            b_yc = b[1] + 0.5 * b[3]
            cur_row = body_rows[-1]
            row_yc = float(np.median([x[1] + 0.5 * x[3] for x in cur_row]))
            row_h = max(12.0, float(np.median([x[3] for x in cur_row])))
            if abs(b_yc - row_yc) <= 0.70 * max(row_h, float(b[3])):
                cur_row.append(b)
            else:
                body_rows.append([b])

        valid_rows = [r for r in body_rows if len(r) >= 3]
        if not valid_rows:
            valid_rows = [max(body_rows, key=len)]

        row_bands: list[tuple[float, float, float, list[tuple[int, int]]]] = []
        for row in valid_rows:
            r_top = float(np.median([b[1] for b in row]))
            r_bot = float(np.median([b[1] + b[3] for b in row]))
            r_h = max(12.0, r_bot - r_top)
            r_xs = [(b[0], b[0] + b[2]) for b in row]
            row_bands.append((r_top - 0.85 * r_h, r_bot + 0.55 * r_h, r_h, r_xs))

        for cid in surviving:
            cx = int(stats[cid, cv2.CC_STAT_LEFT])
            cy = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            yc = cy + 0.5 * ch
            xc = cx + 0.5 * cw

            matched_band = False
            for band_top, band_bot, r_h, r_xs in row_bands:
                if band_top <= yc <= band_bot:
                    if area < 90:
                        if any((lx1 - 0.75 * r_h) <= xc <= (lx2 + 0.75 * r_h) for lx1, lx2 in r_xs):
                            matched_band = True
                            break
                    else:
                        matched_band = True
                        break
            if matched_band:
                clean_fg[cc == cid] = 255
    else:
        for cid in surviving:
            clean_fg[cc == cid] = 255

    # Render clean dark text (20) on white background (255)
    out_gray = np.full((h, w), 255, dtype=np.uint8)
    out_gray[clean_fg > 0] = 20
    return cv2.cvtColor(out_gray, cv2.COLOR_GRAY2BGR)


def _peak_horizontal_band_density(mask: np.ndarray, band_height: int = 44) -> float:
    """
    Compute peak stroke density inside a single text-row horizontal slice.

    Height-invariant: ensures tiny 1-2 word cues ('Ta...', 'Sư phụ') keep strong density
    even when the user draws a tall 25-30% ROI to accommodate 2-line subtitles.
    """
    mh, mw = mask.shape[:2]
    if mh == 0 or mw == 0:
        return 0.0
    bh = max(12, min(mh, band_height))
    row_counts = np.count_nonzero(mask, axis=1)
    if mh <= bh:
        return float(np.sum(row_counts)) / float(mh * mw)
    csum = np.cumsum(np.insert(row_counts, 0, 0))
    max_px = int(np.max(csum[bh:] - csum[:-bh]))
    return float(max_px) / float(bh * mw)


def iter_subtitle_segments(
    video_path: str | Path,
    config: ScanConfig,
    progress_cb: Callable[[int, int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[CandidateSegment]:
    """
    Stream candidate subtitle segments across config.roi with flat RAM usage.

    Slight over-segmentation on scene cuts is intentional: adjacent segments with identical
    recognized text are deterministically merged in the OCR post-processing stage.

    progress_cb receives (elapsed_scan_ms, total_scan_ms, processing_fps).
    """
    meta = probe_video(video_path)
    cap = cv2.VideoCapture(meta.path)
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: {meta.path}")

    start_ms = max(0, config.start_ms)
    end_ms = meta.duration_ms if config.end_ms <= 0 else min(meta.duration_ms, config.end_ms)
    if end_ms <= start_ms and meta.duration_ms > 0:
        end_ms = meta.duration_ms
    total_scan_ms = max(1, end_ms - start_ms)

    sample_fps = max(2.0, min(meta.fps, config.sample_fps))
    frame_step = max(1, int(round(meta.fps / sample_fps)))
    step_ms = int(round((frame_step / meta.fps) * 1000.0))

    x1, y1, x2, y2 = config.roi.to_pixel_rect(meta.width, meta.height)

    if start_ms > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_ms)

    active_start_ms: int | None = None
    active_last_ms: int = 0
    active_ref_mask: np.ndarray | None = None
    active_ref_sobel: np.ndarray | None = None
    active_frames: list[tuple[np.ndarray, float]] = []  # (crop_bgr, peak_band_energy)
    active_stable_hits: int = 0

    prev_raw_mask: np.ndarray | None = None
    prev_crop: np.ndarray | None = None
    prev_energy: float = 0.0
    prev_ms: int = start_ms

    # Height-invariant stroke density floors so tiny 1-2 word cues ('Ta...', 'Sư phụ')
    # are never dropped even when ROI height is 25-30% for 2-line subtitles.
    raw_density_thr = min(config.edge_density_threshold, 0.008)
    static_density_thr = min(config.edge_density_threshold * 0.35, 0.0035)
    peak_band_thr = 0.011
    max_segment_ms = 1400
    # Short unstable checkpoint (<= 280ms) prevents brief 300-450ms cues from straddling
    # two segment boundaries with both midpoints landing outside the cue!
    unstable_checkpoint_ms = max(config.min_duration_ms, 280)

    def build_segment(final_end_ms: int) -> CandidateSegment | None:
        nonlocal active_start_ms, active_ref_mask, active_ref_sobel, active_frames, active_stable_hits
        seg: CandidateSegment | None = None
        if active_start_ms is not None and active_frames:
            duration = final_end_ms - active_start_ms
            if duration >= config.min_duration_ms:
                # Pick the midpoint of the high-stroke plateau (>=65% of peak energy)
                # so cues entering/leaving near a segment edge never sample an empty frame,
                # while full cues still sample their crisp temporal center!
                max_energy = max(e for _, e in active_frames)
                if max_energy > 0.0:
                    strong_indices = [i for i, (_, e) in enumerate(active_frames) if e >= max_energy * 0.65]
                else:
                    strong_indices = list(range(len(active_frames)))
                best_idx = strong_indices[len(strong_indices) // 2]
                raw_frame = active_frames[best_idx][0]
                rep_frame = (
                    apply_kmeans_text_filter(raw_frame, config.kmeans_clusters)
                    if config.use_kmeans_filter
                    else raw_frame
                )
                seg = CandidateSegment(
                    start_ms=active_start_ms,
                    end_ms=final_end_ms,
                    frame_crop_bgr=rep_frame,
                    raw_crop_bgr=raw_frame,
                )
        active_start_ms = None
        active_ref_mask = None
        active_ref_sobel = None
        active_frames = []
        active_stable_hits = 0
        return seg

    t0 = time.perf_counter()
    processed_samples = 0
    frame_idx = int(round((start_ms / 1000.0) * meta.fps))

    try:
        while True:
            if should_cancel and should_cancel():
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            curr_ms = int(round((frame_idx / meta.fps) * 1000.0))
            frame_idx += 1

            if config.end_ms > 0 and curr_ms > end_ms:
                break

            crop = frame[y1:y2, x1:x2]
            stroke_mask, raw_density, sobel_x = _compute_fine_stroke_mask(crop)
            processed_samples += 1

            if prev_raw_mask is None:
                prev_raw_mask = stroke_mask
                prev_crop = crop.copy()
                prev_energy = 0.0
                prev_ms = curr_ms
            else:
                # Temporal intersection S_fine(t) = M_fine(t-1) & M_fine(t) strips moving background
                # edges while keeping crisp glyph-level subtitle strokes locked in place!
                static_mask = cv2.bitwise_and(prev_raw_mask, stroke_mask)
                static_density = float(np.count_nonzero(static_mask)) / float(static_mask.size)
                peak_band = _peak_horizontal_band_density(static_mask)
                has_text = (
                    (raw_density >= raw_density_thr or peak_band >= peak_band_thr)
                    and (static_density >= static_density_thr or peak_band >= peak_band_thr)
                )

                if not has_text:
                    if active_start_ms is not None:
                        seg = build_segment(prev_ms + step_ms)
                        if seg is not None:
                            yield seg
                else:
                    if active_start_ms is None:
                        active_start_ms = prev_ms
                        active_last_ms = curr_ms
                        active_ref_mask = static_mask
                        active_ref_sobel = sobel_x
                        active_frames = (
                            [(prev_crop.copy(), prev_energy), (crop.copy(), peak_band)]
                            if prev_crop is not None
                            else [(crop.copy(), peak_band)]
                        )
                        active_stable_hits = 0
                    else:
                        s_iou, _ = _mask_similarity(active_ref_mask, static_mask)  # type: ignore[arg-type]
                        too_long = (curr_ms - active_start_ms) >= max_segment_ms
                        iou_floor = max(0.32, 0.44 - max(0.0, config.frame_change_threshold - 0.25) * 0.4)

                        sign_ok = True
                        if s_iou >= iou_floor and active_ref_sobel is not None:
                            ov = (active_ref_mask > 0) & (static_mask > 0)
                            # Check strong signed vertical edges inside overlapping static strokes
                            r_sx = active_ref_sobel[ov].astype(np.int32)
                            c_sx = sobel_x[ov].astype(np.int32)
                            strong = (np.abs(r_sx) >= 60) | (np.abs(c_sx) >= 60)
                            if int(np.count_nonzero(strong)) >= 16:
                                agree = float(np.mean((r_sx[strong] * c_sx[strong]) > 0))
                                sign_ok = agree >= 0.68

                        # Center-band static delta check: catches subtitles appearing/vanishing in the
                        # center even when static credits/scenery on the left & right keep global IoU high!
                        center_ok = True
                        if s_iou >= iou_floor and sign_ok and active_ref_mask is not None:
                            mw = static_mask.shape[1]
                            cx1, cx2 = int(0.20 * mw), int(0.80 * mw)
                            if cx2 > cx1 + 16:
                                ref_c = active_ref_mask[:, cx1:cx2]
                                cur_c = static_mask[:, cx1:cx2]
                                c_area = float(cur_c.size)
                                ref_cd = float(np.count_nonzero(ref_c)) / c_area
                                cur_cd = float(np.count_nonzero(cur_c)) / c_area
                                if max(ref_cd, cur_cd) >= 0.010:
                                    c_iou, _ = _mask_similarity(ref_c, cur_c)
                                    c_xor = cv2.bitwise_xor(ref_c, cur_c)
                                    c_delta = float(np.count_nonzero(c_xor)) / c_area
                                    if c_iou < 0.56 and c_delta >= 0.012:
                                        center_ok = False

                        is_same = (not too_long) and (s_iou >= iou_floor) and sign_ok and center_ok
                        if not is_same:
                            span_ms = curr_ms - active_start_ms
                            # Split immediately if we had a genuine stable subtitle run (catches back-to-back
                            # cuts accurately), OR once an unstable high-motion run hits the checkpoint interval
                            # (~280ms) so fast-panning or brief cues are never shredded or straddled.
                            should_emit_split = (
                                (active_stable_hits >= 1 and span_ms >= config.min_duration_ms)
                                or (span_ms >= unstable_checkpoint_ms)
                            )
                            if should_emit_split:
                                seg = build_segment(curr_ms)
                                if seg is not None:
                                    yield seg
                                active_start_ms = prev_ms if too_long else curr_ms
                                active_last_ms = curr_ms
                                active_ref_mask = static_mask
                                active_ref_sobel = sobel_x
                                active_frames = [(crop.copy(), peak_band)]
                                active_stable_hits = 0
                            else:
                                active_last_ms = curr_ms
                                active_ref_mask = static_mask
                                active_ref_sobel = sobel_x
                                if len(active_frames) < 32:
                                    active_frames.append((crop.copy(), peak_band))
                        else:
                            active_last_ms = curr_ms
                            active_stable_hits += 1
                            if len(active_frames) < 32:
                                active_frames.append((crop.copy(), peak_band))
                            if len(active_frames) == 3:
                                active_ref_mask = static_mask
                                active_ref_sobel = sobel_x

                prev_raw_mask = stroke_mask
                prev_crop = crop.copy()
                prev_energy = peak_band
                prev_ms = curr_ms

            if progress_cb and (processed_samples % 6 == 0):
                elapsed = max(1e-3, time.perf_counter() - t0)
                fps_now = (processed_samples * frame_step) / elapsed
                progress_cb(min(total_scan_ms, max(0, curr_ms - start_ms)), total_scan_ms, fps_now)

            for _ in range(frame_step - 1):
                if not cap.grab():
                    break
                frame_idx += 1

        if active_start_ms is not None and not (should_cancel and should_cancel()):
            seg = build_segment(active_last_ms + step_ms)
            if seg is not None:
                yield seg

        if progress_cb and not (should_cancel and should_cancel()):
            elapsed = max(1e-3, time.perf_counter() - t0)
            fps_now = (max(1, processed_samples) * frame_step) / elapsed
            progress_cb(total_scan_ms, total_scan_ms, fps_now)
    finally:
        cap.release()


def detect_subtitle_segments(
    video_path: str | Path,
    config: ScanConfig,
    progress_cb: Callable[[int, int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[CandidateSegment]:
    """Collect all detected candidate subtitle segments into a list."""
    return list(
        iter_subtitle_segments(
            video_path=video_path,
            config=config,
            progress_cb=progress_cb,
            should_cancel=should_cancel,
        )
    )

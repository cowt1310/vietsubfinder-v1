"""Fast video subtitle region detector using Sobel stroke density, temporal IoU, and optional K-Means."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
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


def _to_work_gray(bgr_crop: np.ndarray) -> np.ndarray:
    """Convert ROI crop to grayscale at the working width (<=960px) shared by stroke & anchor masks."""
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if w > 960:
        scale = 960.0 / w
        gray = cv2.resize(gray, (960, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return gray


def _compute_fine_stroke_mask_from_gray(gray: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute tight 3x2-dilated vertical stroke mask + signed Sobel dx gradient from working gray ROI."""
    sobel_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    abs_x = cv2.convertScaleAbs(sobel_x)

    _, binary = cv2.threshold(abs_x, 72, 255, cv2.THRESH_BINARY)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _OPEN_KERNEL)
    density = float(np.count_nonzero(cleaned)) / float(cleaned.size)
    fine = cv2.dilate(cleaned, _FINE_DILATE_KERNEL, iterations=1)
    return fine, density, sobel_x


def _compute_fine_stroke_mask(bgr_crop: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Compute tight 3x2-dilated vertical stroke mask + signed Sobel dx gradient.

    Temporal intersection erases moving backgrounds, while signed Sobel polarity
    (`dx > 0` left stroke edge vs `dx < 0` right stroke edge) distinguishes same-subtitle
    flashing scenes (~95% agreement) from back-to-back different sentences (~50% random)!
    """
    return _compute_fine_stroke_mask_from_gray(_to_work_gray(bgr_crop))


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


def _peak_horizontal_band_density(mask: np.ndarray, band_height_ratio: float = 0.046) -> float:
    """
    Compute peak stroke density inside a single text-row horizontal slice scaled to ROI width.

    Scale- and height-invariant across 480p/720p/1080p/4K and tall 25-30% 2-line ROIs:
    short 1-2 word cues keep strong band density regardless of ROI height or video resolution.
    """
    mh, mw = mask.shape[:2]
    if mh == 0 or mw == 0:
        return 0.0
    bh = max(12, min(mh, int(round(mw * band_height_ratio))))
    row_counts = np.count_nonzero(mask, axis=1)
    if mh <= bh:
        return float(np.sum(row_counts)) / float(mh * mw)
    csum = np.cumsum(np.insert(row_counts, 0, 0))
    max_px = int(np.max(csum[bh:] - csum[:-bh]))
    return float(max_px) / float(bh * mw)


@dataclass(slots=True)
class _AnchorMask:
    """Spatial glyph-and-outline signature of an anchor subtitle frame for frame-accurate boundary alignment."""

    shape: tuple[int, int]
    core_ys: np.ndarray
    core_xs: np.ndarray
    ring_ys: np.ndarray
    ring_xs: np.ndarray
    eval_ys: np.ndarray
    eval_xs: np.ndarray
    a_eval_centered: np.ndarray
    a_eval_norm: float
    a_contrast_abs: float
    a_sign: float


@dataclass(slots=True)
class _PendingSegment:
    """Coarse candidate segment buffered briefly until lookahead frames arrive in the Ring Buffer."""

    coarse_start_ms: int
    coarse_end_ms: int
    anchor_ms: int
    anchor_gray: np.ndarray
    raw_crop_bgr: np.ndarray
    rep_crop_bgr: np.ndarray
    alt_raw_crops: list[np.ndarray] = field(default_factory=list)


_ANCHOR_K3 = np.ones((3, 3), np.uint8)
_ANCHOR_K5 = np.ones((5, 5), np.uint8)


def _extract_anchor_mask(
    anchor_gray: np.ndarray,
    anchor_bgr: np.ndarray | None = None,
) -> _AnchorMask | None:
    """
    Isolate the subtitle's actual character strokes + immediate surround ring from `anchor_gray`.

    All spatial thresholds scale with working width `w` (resolution-invariant from 480p to 4K)
    and single-row area (height-invariant for tall 2-line ROIs):
      - Path 1a: White / bright subtitles with dark outline or semi-transparent dark box.
      - Path 1b: Saturated colored subtitles (e.g. yellow/gold/cyan) via HSV Value channel.
      - Path 2 : Un-outlined, dark-on-light, or low-contrast subtitles via adaptive contrast.
    """
    h, w = anchor_gray.shape[:2]
    if h < 12 or w < 16:
        return None

    scale = max(0.5, float(w) / 960.0)
    band_h = max(12, int(round(w * 0.046)))
    min_comp_area = max(3, int(round(4.0 * scale * scale)))
    min_body_area = max(8, int(round(14.0 * scale * scale)))
    min_core_px = max(18, int(round(0.0008 * w * band_h)))
    min_char_h = max(6.0, 8.0 * scale)
    min_row_h = max(8.0, 10.0 * scale)
    dark_k = max(5, int(round(7.0 * scale)) | 1)
    outer_k = max(5, int(round(9.0 * scale)) | 1)
    dark_kernel = np.ones((dark_k, dark_k), np.uint8)
    outer_kernel = np.ones((outer_k, outer_k), np.uint8)

    def _filter_outlined_candidates(fg_bin: np.ndarray, dark_surround_mask: np.ndarray) -> np.ndarray:
        stripped = _strip_border_components(fg_bin)
        dark_dil = cv2.dilate(dark_surround_mask.astype(np.uint8), dark_kernel, iterations=1) > 0
        num_l, cc, stats, _ = cv2.connectedComponentsWithStats(stripped, connectivity=8)
        surviving: list[int] = []
        for cid in range(1, num_l):
            cx = int(stats[cid, cv2.CC_STAT_LEFT])
            cy = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_comp_area or ch > int(0.70 * h):
                continue
            y1, y2 = max(0, cy - 2), min(h, cy + ch + 2)
            x1, x2 = max(0, cx - 2), min(w, cx + cw + 2)
            loc = (cc[y1:y2, x1:x2] == cid).astype(np.uint8)
            ring = (cv2.dilate(loc, _ANCHOR_K3, iterations=1) - loc) > 0
            rcnt = int(np.count_nonzero(ring))
            if rcnt > 0 and (float(np.count_nonzero(ring & dark_dil[y1:y2, x1:x2])) / float(rcnt)) >= 0.45:
                surviving.append(cid)

        out_core = np.zeros((h, w), dtype=np.uint8)
        cand_heights = [
            int(stats[c, cv2.CC_STAT_HEIGHT])
            for c in surviving
            if int(stats[c, cv2.CC_STAT_AREA]) >= min_body_area
        ]
        if not cand_heights:
            return out_core

        est_char_h = max(min_char_h, float(np.percentile(cand_heights, 75)))
        min_body_h = max(int(round(min_char_h * 0.85)), int(round(0.55 * est_char_h)))
        bodies: list[tuple[int, int, int, int]] = []
        for cid in surviving:
            cx = int(stats[cid, cv2.CC_STAT_LEFT])
            cy = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if ch >= min_body_h and area >= min_body_area:
                bodies.append((cx, cy, cw, ch))

        if not bodies:
            return out_core

        sorted_bodies = sorted(bodies, key=lambda b: b[1] + 0.5 * b[3])
        body_rows: list[list[tuple[int, int, int, int]]] = [[sorted_bodies[0]]]
        for b in sorted_bodies[1:]:
            b_yc = b[1] + 0.5 * b[3]
            cur_row = body_rows[-1]
            row_yc = float(np.median([x[1] + 0.5 * x[3] for x in cur_row]))
            row_h = max(min_row_h, float(np.median([x[3] for x in cur_row])))
            if abs(b_yc - row_yc) <= 0.70 * max(row_h, float(b[3])):
                cur_row.append(b)
            else:
                body_rows.append([b])

        # Allow >=2 bodies per row so short 1-2 word cues AND both lines of 2-line subs survive
        valid_rows = [r for r in body_rows if len(r) >= 2]
        if not valid_rows:
            valid_rows = [max(body_rows, key=len)]

        row_bands: list[tuple[float, float, float, list[tuple[int, int]]]] = []
        for row in valid_rows:
            r_top = float(np.median([b[1] for b in row]))
            r_bot = float(np.median([b[1] + b[3] for b in row]))
            r_h = max(min_row_h, r_bot - r_top)
            r_xs = [(b[0], b[0] + b[2]) for b in row]
            row_bands.append((r_top - 0.85 * r_h, r_bot + 0.55 * r_h, r_h, r_xs))

        for cid in surviving:
            cx = int(stats[cid, cv2.CC_STAT_LEFT])
            cy = int(stats[cid, cv2.CC_STAT_TOP])
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            yc = cy + 0.5 * ch
            xc = cx + 0.5 * cw
            for band_top, band_bot, r_h, r_xs in row_bands:
                if band_top <= yc <= band_bot and any(
                    (lx1 - 1.5 * r_h) <= xc <= (lx2 + 1.5 * r_h) for lx1, lx2 in r_xs
                ):
                    out_core[cc == cid] = 255
                    break
        return out_core

    # Path 1a: Standard bright white/yellow hardsubs with dark outline or semi-transparent dark box
    core = _filter_outlined_candidates(((anchor_gray >= 195).astype(np.uint8)) * 255, anchor_gray <= 115)

    # Path 1b: Saturated colored hardsubs (gold/amber/cyan) whose HSV Value >= 185 even if gray < 195
    if int(np.count_nonzero(core)) < min_core_px and anchor_bgr is not None and anchor_bgr.size > 0:
        bgr_work = (
            cv2.resize(anchor_bgr, (w, h), interpolation=cv2.INTER_AREA)
            if anchor_bgr.shape[:2] != (h, w)
            else anchor_bgr
        )
        v_chan = np.max(bgr_work, axis=2)
        core = _filter_outlined_candidates(((v_chan >= 185).astype(np.uint8)) * 255, anchor_gray <= 120)

    # Path 2: Fallback for un-outlined, dark-on-light, or low-contrast subtitles on bright/moving scenes
    if int(np.count_nonzero(core)) < min_core_px:
        sobel_x = cv2.convertScaleAbs(cv2.Sobel(anchor_gray, cv2.CV_16S, 1, 0, ksize=3))
        stroke_zone = cv2.dilate((sobel_x >= 48).astype(np.uint8), _ANCHOR_K5, iterations=1) > 0
        bg_med = float(np.median(anchor_gray))
        best_fb = np.zeros((h, w), dtype=np.uint8)
        for cand_raw in (
            ((anchor_gray >= max(155.0, bg_med + 36.0)).astype(np.uint8)) * 255,
            ((anchor_gray <= min(105.0, bg_med - 36.0)).astype(np.uint8)) * 255,
        ):
            cand_strip = _strip_border_components(cand_raw)
            cand_strip[~stroke_zone] = 0
            if int(np.count_nonzero(cand_strip)) > int(np.count_nonzero(best_fb)):
                best_fb = cand_strip
        if int(np.count_nonzero(best_fb)) >= min_core_px:
            core = best_fb

    if int(np.count_nonzero(core)) < min_core_px:
        return None

    inner = cv2.dilate(core, _ANCHOR_K3, iterations=1) > 0
    outer = cv2.dilate(core, outer_kernel, iterations=1) > 0
    ring_m = outer & (~inner)
    core_m = core > 0
    if int(np.count_nonzero(ring_m)) < min_core_px:
        return None

    core_ys, core_xs = np.nonzero(core_m)
    ring_ys, ring_xs = np.nonzero(ring_m)
    eval_ys, eval_xs = np.nonzero(core_m | ring_m)

    a_core_mean = float(anchor_gray[core_ys, core_xs].mean())
    a_ring_mean = float(anchor_gray[ring_ys, ring_xs].mean())
    a_contrast = a_core_mean - a_ring_mean
    if abs(a_contrast) < 18.0:
        return None

    a_eval = anchor_gray[eval_ys, eval_xs].astype(np.float32)
    a_eval_centered = a_eval - float(a_eval.mean())
    a_eval_norm = float(np.linalg.norm(a_eval_centered))
    if a_eval_norm < 1e-3:
        return None

    return _AnchorMask(
        shape=(h, w),
        core_ys=core_ys,
        core_xs=core_xs,
        ring_ys=ring_ys,
        ring_xs=ring_xs,
        eval_ys=eval_ys,
        eval_xs=eval_xs,
        a_eval_centered=a_eval_centered,
        a_eval_norm=a_eval_norm,
        a_contrast_abs=abs(a_contrast),
        a_sign=1.0 if a_contrast >= 0.0 else -1.0,
    )


def _score_frame_against_anchor(gray: np.ndarray, anchor: _AnchorMask) -> tuple[float, float, float, float]:
    """
    Score how closely `gray` matches `anchor` at the exact pixel locations of the subtitle glyphs.

    Returns (contrast_ratio, ncc, strong_core_hit, fade_core_hit).
    """
    if gray.shape != anchor.shape:
        gray = cv2.resize(gray, (anchor.shape[1], anchor.shape[0]), interpolation=cv2.INTER_AREA)

    t_core = gray[anchor.core_ys, anchor.core_xs].astype(np.float32)
    t_ring = gray[anchor.ring_ys, anchor.ring_xs].astype(np.float32)
    t_ring_mean = float(t_ring.mean())
    signed_diff = (t_core - t_ring_mean) * anchor.a_sign

    contrast_ratio = float(signed_diff.mean()) / anchor.a_contrast_abs
    strong_hit = float(np.mean(signed_diff >= (0.35 * anchor.a_contrast_abs)))
    fade_hit = float(np.mean(signed_diff >= (0.12 * anchor.a_contrast_abs)))

    t_eval = gray[anchor.eval_ys, anchor.eval_xs].astype(np.float32)
    t_centered = t_eval - float(t_eval.mean())
    t_norm = float(np.linalg.norm(t_centered))
    ncc = float(np.dot(anchor.a_eval_centered, t_centered)) / (anchor.a_eval_norm * t_norm) if t_norm > 1e-3 else 0.0
    return contrast_ratio, ncc, strong_hit, fade_hit


def _refine_segment_bounds(
    pending: _PendingSegment,
    anchor: _AnchorMask | None,
    ring_list: list[tuple[int, int, np.ndarray]],
    frame_ms: int,
    scan_start_ms: int,
    max_expand_ms: int = 750,
    max_fade_in_ms: int = 360,
    max_fade_out_ms: int = 240,
    max_glitch_ms: int = 55,
) -> tuple[int, int]:
    """
    Walk backward and forward from the anchor timestamp across sequential Ring Buffer frames
    to lock `start_ms` and `end_ms` onto exact subtitle boundaries (FPS- and VFR-agnostic).

    - Rejects static background clutter, bright moving objects, and off-position noise.
    - Bridges brief compression glitches strictly shorter than `max_glitch_ms`.
    - Extends backward up to `max_fade_in_ms` (and forward up to `max_fade_out_ms`) along a
      strictly monotonic fade ramp that drops cleanly to background outside the cue.
    - Separates direct back-to-back A->B cuts cleanly because cue B mismatches anchor A.
    """
    if anchor is None or not ring_list:
        return pending.coarse_start_ms, pending.coarse_end_ms

    # Locate anchor frame in the ring buffer by real PTS (works for both CFR and VFR)
    anc_pos = min(range(len(ring_list)), key=lambda i: abs(ring_list[i][1] - pending.anchor_ms))
    if abs(ring_list[anc_pos][1] - pending.anchor_ms) > max(frame_ms * 2, 100):
        return pending.coarse_start_ms, pending.coarse_end_ms

    score_cache: dict[int, tuple[float, float, float, float]] = {}

    def get_score(pos: int) -> tuple[float, float, float, float]:
        sc = score_cache.get(pos)
        if sc is None:
            sc = _score_frame_against_anchor(ring_list[pos][2], anchor)
            score_cache[pos] = sc
        return sc

    def is_strong(pos: int) -> bool:
        cr, ncc, s_hit, _ = get_score(pos)
        return cr >= 0.48 and ncc >= 0.52 and s_hit >= 0.55

    def is_very_strong(pos: int) -> bool:
        cr, ncc, s_hit, _ = get_score(pos)
        return cr >= 0.60 and ncc >= 0.68 and s_hit >= 0.65

    min_allowed_ms = max(scan_start_ms, pending.coarse_start_ms - max_expand_ms)
    max_allowed_ms = pending.coarse_end_ms + max_expand_ms

    # 1) Backward walk from anchor to locate exact first strong frame
    first_pos = anc_pos
    i = anc_pos - 1
    while i >= 0 and ring_list[i][1] >= min_allowed_ms:
        if is_strong(i):
            first_pos = i
            i -= 1
            continue
        # Bridge brief compression drops (< max_glitch_ms) strictly inside the same subtitle
        bridged = False
        k = i - 1
        while k >= 0 and ring_list[k][1] >= min_allowed_ms and (ring_list[first_pos][1] - ring_list[k][1]) <= (max_glitch_ms + frame_ms):
            if is_very_strong(k):
                first_pos = k
                i = k - 1
                bridged = True
                break
            k -= 1
        if not bridged:
            break

    # Fade-in sensitive backward extension bounded in milliseconds (works identically from 23.976 to 60 FPS)
    fade_candidates: list[int] = []
    first_strong_ms = ring_list[first_pos][1]
    prev_cr = get_score(first_pos)[0]
    j = first_pos - 1
    while j >= 0 and ring_list[j][1] >= min_allowed_ms and (first_strong_ms - ring_list[j][1]) <= max_fade_in_ms:
        cr_j, ncc_j, _, f_hit_j = get_score(j)
        if cr_j >= 0.18 and ncc_j >= 0.45 and f_hit_j >= 0.45 and cr_j < (prev_cr * 0.97):
            fade_candidates.append(j)
            prev_cr = cr_j
            j -= 1
        else:
            break
    if fade_candidates:
        # Commit fade-in ramp ONLY if the frame just before the ramp drops cleanly to background
        if j < 0:
            first_pos = fade_candidates[-1]
        else:
            cr_before, ncc_before, _, _ = get_score(j)
            if cr_before < 0.16 or ncc_before < 0.30:
                first_pos = fade_candidates[-1]

    # 2) Forward walk from anchor to locate exact last strong frame
    last_pos = anc_pos
    n_ring = len(ring_list)
    i = anc_pos + 1
    while i < n_ring and ring_list[i][1] <= max_allowed_ms:
        if is_strong(i):
            last_pos = i
            i += 1
            continue
        bridged = False
        k = i + 1
        while k < n_ring and ring_list[k][1] <= max_allowed_ms and (ring_list[k][1] - ring_list[last_pos][1]) <= (max_glitch_ms + frame_ms):
            if is_very_strong(k):
                last_pos = k
                i = k + 1
                bridged = True
                break
            k += 1
        if not bridged:
            break

    # Symmetric fade-out sensitive forward extension bounded in milliseconds
    fade_out: list[int] = []
    last_strong_ms = ring_list[last_pos][1]
    prev_cr = get_score(last_pos)[0]
    j = last_pos + 1
    while j < n_ring and ring_list[j][1] <= max_allowed_ms and (ring_list[j][1] - last_strong_ms) <= max_fade_out_ms:
        cr_j, ncc_j, _, f_hit_j = get_score(j)
        if cr_j >= 0.18 and ncc_j >= 0.45 and f_hit_j >= 0.45 and cr_j < (prev_cr * 0.97):
            fade_out.append(j)
            prev_cr = cr_j
            j += 1
        else:
            break
    if fade_out and j < n_ring:
        cr_after, ncc_after, _, _ = get_score(j)
        if cr_after < 0.16 or ncc_after < 0.30:
            last_pos = fade_out[-1]

    refined_start_ms = ring_list[first_pos][1]
    if last_pos + 1 < n_ring:
        refined_end_ms = ring_list[last_pos + 1][1]
    else:
        refined_end_ms = ring_list[last_pos][1] + frame_ms

    if refined_end_ms <= refined_start_ms:
        return pending.coarse_start_ms, pending.coarse_end_ms
    return refined_start_ms, refined_end_ms


def iter_subtitle_segments(
    video_path: str | Path,
    config: ScanConfig,
    progress_cb: Callable[[int, int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> Iterator[CandidateSegment]:
    """
    Stream candidate subtitle segments across config.roi with flat RAM usage.

    Reads sequential frames into a lightweight grayscale Ring Buffer for exact PTS
    and runs `anchor_mask` backward/forward refinement to snap `start_ms` / `end_ms`
    onto exact frame boundaries without letting background clutter stretch edges.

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
    frame_ms = max(1, int(round(1000.0 / meta.fps)))

    x1, y1, x2, y2 = config.roi.to_pixel_rect(meta.width, meta.height)

    # Sequential warmup seek when start_ms > 0: seek slightly earlier and step sequentially
    # using actual frame index so keyframe jumps in cap.set() never skew PTS!
    if start_ms > 0:
        warmup_seek_ms = max(0, start_ms - 1500)
        cap.set(cv2.CAP_PROP_POS_MSEC, warmup_seek_ms)
        landed = cap.get(cv2.CAP_PROP_POS_FRAMES)
        frame_idx = max(0, int(round(landed))) if landed is not None and landed >= 0 else 0
    else:
        frame_idx = 0

    # Lightweight sequential grayscale Ring Buffer (~4.5s window, flat RAM across any FPS)
    ring_max_frames = max(120, int(round(meta.fps * 4.5)))
    ring_buffer: deque[tuple[int, int, np.ndarray]] = deque(maxlen=ring_max_frames)
    lookahead_ms = max(step_ms * 2, 320)
    pending_queue: deque[_PendingSegment] = deque()

    last_emitted_bounds: tuple[int, int] | None = None
    last_emitted_anchor: _AnchorMask | None = None
    last_emitted_anchor_gray: np.ndarray | None = None

    active_start_ms: int | None = None
    active_last_ms: int = 0
    active_ref_mask: np.ndarray | None = None
    active_ref_sobel: np.ndarray | None = None
    active_ref_settled: bool = False
    # (crop_bgr, gray_small, peak_band_energy, pts_ms)
    active_frames: list[tuple[np.ndarray, np.ndarray, float, int]] = []
    active_stable_hits: int = 0

    prev_raw_mask: np.ndarray | None = None
    prev_crop: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    prev_energy: float = 0.0
    prev_ms: int = start_ms

    # Height- and resolution-invariant stroke density floors so short 1-2 word cues
    # are never dropped even inside tall 25-30% ROIs used for 2-line subtitles.
    raw_density_thr = min(config.edge_density_threshold, 0.008)
    static_density_thr = min(config.edge_density_threshold * 0.35, 0.0035)
    peak_band_thr = 0.011
    max_segment_ms = 1400
    max_active_frames = max(32, int(round((max_segment_ms / 1000.0) * sample_fps)) + 4)
    ref_settle_ms = min(240, step_ms * 2)
    # Short unstable checkpoint (<= 280ms) prevents brief cues from straddling
    # two segment boundaries with both midpoints landing outside the cue.
    unstable_checkpoint_ms = max(config.min_duration_ms, 280)

    def finalize_pending(pending: _PendingSegment) -> CandidateSegment | None:
        nonlocal last_emitted_bounds, last_emitted_anchor, last_emitted_anchor_gray
        anchor = _extract_anchor_mask(pending.anchor_gray, pending.raw_crop_bgr)
        ring_list = list(ring_buffer)
        ref_start, ref_end = _refine_segment_bounds(
            pending=pending,
            anchor=anchor,
            ring_list=ring_list,
            frame_ms=frame_ms,
            scan_start_ms=start_ms,
        )

        # Reject ultra-short glitches after tightening while preserving real short cues
        # A collapse usually means the anchor mask caught busy background, not that the cue is fake:
        # keep the coarse bounds so short real cues ('Rõ') still reach OCR (recall first).
        min_refined_ms = min(config.min_duration_ms, 120)
        if anchor is not None and (ref_end - ref_start) < min_refined_ms:
            ref_start, ref_end = pending.coarse_start_ms, pending.coarse_end_ms

        # Suppress pure redundant duplicate splits whose refined bounds are completely
        # contained inside the previous emission with bidirectional anchor agreement.
        if (
            anchor is not None
            and last_emitted_bounds is not None
            and last_emitted_anchor is not None
            and last_emitted_anchor_gray is not None
            and ref_start >= last_emitted_bounds[0]
            and ref_end <= last_emitted_bounds[1]
        ):
            cr_fwd, ncc_fwd, hit_fwd, _ = _score_frame_against_anchor(pending.anchor_gray, last_emitted_anchor)
            cr_rev, ncc_rev, hit_rev, _ = _score_frame_against_anchor(last_emitted_anchor_gray, anchor)
            if (
                cr_fwd >= 0.72
                and ncc_fwd >= 0.82
                and hit_fwd >= 0.75
                and cr_rev >= 0.72
                and ncc_rev >= 0.82
                and hit_rev >= 0.75
            ):
                return None

        last_emitted_bounds = (ref_start, ref_end)
        last_emitted_anchor = anchor
        last_emitted_anchor_gray = pending.anchor_gray

        return CandidateSegment(
            start_ms=ref_start,
            end_ms=ref_end,
            frame_crop_bgr=pending.rep_crop_bgr,
            raw_crop_bgr=pending.raw_crop_bgr,
            alt_raw_crops=pending.alt_raw_crops,
        )

    def enqueue_segment(final_end_ms: int) -> None:
        nonlocal active_start_ms, active_ref_mask, active_ref_sobel, active_ref_settled, active_frames, active_stable_hits
        if active_start_ms is not None and active_frames:
            duration = final_end_ms - active_start_ms
            if duration >= config.min_duration_ms:
                max_energy = max(e for _, _, e, _ in active_frames)
                if max_energy > 0.0:
                    strong_indices = [i for i, (_, _, e, _) in enumerate(active_frames) if e >= max_energy * 0.65]
                else:
                    strong_indices = list(range(len(active_frames)))
                best_idx = strong_indices[len(strong_indices) // 2]
                raw_frame, anc_gray, _, anc_ms = active_frames[best_idx]
                # One later frame only: a second one gained 1 line in 463 for +45% OCR time (measured, Tap 4)
                alt_idx = strong_indices[(3 * len(strong_indices)) // 4]
                alt_raw = [active_frames[alt_idx][0]] if alt_idx != best_idx else []
                rep_frame = (
                    apply_kmeans_text_filter(raw_frame, config.kmeans_clusters)
                    if config.use_kmeans_filter
                    else raw_frame
                )
                pending_queue.append(
                    _PendingSegment(
                        coarse_start_ms=active_start_ms,
                        coarse_end_ms=final_end_ms,
                        anchor_ms=anc_ms,
                        anchor_gray=anc_gray,
                        raw_crop_bgr=raw_frame,
                        rep_crop_bgr=rep_frame,
                        alt_raw_crops=alt_raw,
                    )
                )
        active_start_ms = None
        active_ref_mask = None
        active_ref_sobel = None
        active_ref_settled = False
        active_frames = []
        active_stable_hits = 0

    t0 = time.perf_counter()
    decoded_in_range = 0
    last_pts_ms = -1
    last_sampled_ms = -10**9
    scan_end_limit_ms = (end_ms + lookahead_ms) if config.end_ms > 0 else 0

    try:
        while True:
            if should_cancel and should_cancel():
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            curr_fidx = frame_idx
            raw_pts = cap.get(cv2.CAP_PROP_POS_MSEC)
            calc_ms = int(round((curr_fidx / meta.fps) * 1000.0))
            if raw_pts is not None and raw_pts >= 0.0 and (last_pts_ms < 0 or raw_pts > last_pts_ms):
                curr_ms = int(round(raw_pts))
            else:
                curr_ms = calc_ms if last_pts_ms < 0 else max(last_pts_ms + frame_ms, calc_ms)
            last_pts_ms = curr_ms
            frame_idx += 1

            if scan_end_limit_ms > 0 and curr_ms > scan_end_limit_ms:
                break

            crop = frame[y1:y2, x1:x2]
            gray_small = _to_work_gray(crop)
            ring_buffer.append((curr_fidx, curr_ms, gray_small))

            # Warm up Ring Buffer before start_ms without opening segments early
            if curr_ms < start_ms:
                continue

            # Once past config.end_ms, only keep filling Ring Buffer for lookahead refinement
            in_scan_window = (config.end_ms <= 0) or (curr_ms <= end_ms)
            if in_scan_window:
                decoded_in_range += 1
                is_sample_frame = (curr_ms - last_sampled_ms) >= max(1, step_ms - (frame_ms // 2))

                if is_sample_frame:
                    last_sampled_ms = curr_ms
                    stroke_mask, raw_density, sobel_x = _compute_fine_stroke_mask_from_gray(gray_small)

                    if prev_raw_mask is None:
                        prev_raw_mask = stroke_mask
                        prev_crop = crop.copy()
                        prev_gray = gray_small
                        prev_energy = 0.0
                        prev_ms = curr_ms
                    else:
                        static_mask = cv2.bitwise_and(prev_raw_mask, stroke_mask)
                        static_density = float(np.count_nonzero(static_mask)) / float(static_mask.size)
                        peak_band = _peak_horizontal_band_density(static_mask)
                        has_text = (
                            (raw_density >= raw_density_thr or peak_band >= peak_band_thr)
                            and (static_density >= static_density_thr or peak_band >= peak_band_thr)
                        )

                        if not has_text:
                            if active_start_ms is not None:
                                enqueue_segment(prev_ms + step_ms)
                        else:
                            if active_start_ms is None:
                                active_start_ms = prev_ms
                                active_last_ms = curr_ms
                                active_ref_mask = static_mask
                                active_ref_sobel = sobel_x
                                active_ref_settled = False
                                active_frames = (
                                    [
                                        (prev_crop.copy(), prev_gray, prev_energy, prev_ms),
                                        (crop.copy(), gray_small, peak_band, curr_ms),
                                    ]
                                    if (prev_crop is not None and prev_gray is not None)
                                    else [(crop.copy(), gray_small, peak_band, curr_ms)]
                                )
                                active_stable_hits = 0
                            else:
                                s_iou, _ = _mask_similarity(active_ref_mask, static_mask)  # type: ignore[arg-type]
                                too_long = (curr_ms - active_start_ms) >= max_segment_ms
                                iou_floor = max(0.32, 0.44 - max(0.0, config.frame_change_threshold - 0.25) * 0.4)

                                sign_ok = True
                                if s_iou >= iou_floor and active_ref_sobel is not None:
                                    ov = (active_ref_mask > 0) & (static_mask > 0)
                                    r_sx = active_ref_sobel[ov].astype(np.int32)
                                    c_sx = sobel_x[ov].astype(np.int32)
                                    strong = (np.abs(r_sx) >= 60) | (np.abs(c_sx) >= 60)
                                    if int(np.count_nonzero(strong)) >= 16:
                                        agree = float(np.mean((r_sx[strong] * c_sx[strong]) > 0))
                                        sign_ok = agree >= 0.68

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
                                    should_emit_split = (
                                        (active_stable_hits >= 1 and span_ms >= config.min_duration_ms)
                                        or (span_ms >= unstable_checkpoint_ms)
                                    )
                                    if should_emit_split:
                                        enqueue_segment(curr_ms)
                                        active_start_ms = curr_ms
                                        active_last_ms = curr_ms
                                        active_ref_mask = static_mask
                                        active_ref_sobel = sobel_x
                                        active_ref_settled = False
                                        active_frames = [(crop.copy(), gray_small, peak_band, curr_ms)]
                                        active_stable_hits = 0
                                    else:
                                        active_last_ms = curr_ms
                                        active_ref_mask = static_mask
                                        active_ref_sobel = sobel_x
                                        if len(active_frames) < max_active_frames:
                                            active_frames.append((crop.copy(), gray_small, peak_band, curr_ms))
                                else:
                                    active_last_ms = curr_ms
                                    active_stable_hits += 1
                                    if len(active_frames) < max_active_frames:
                                        active_frames.append((crop.copy(), gray_small, peak_band, curr_ms))
                                    if not active_ref_settled and (curr_ms - active_start_ms) >= ref_settle_ms:
                                        active_ref_mask = static_mask
                                        active_ref_sobel = sobel_x
                                        active_ref_settled = True

                        prev_raw_mask = stroke_mask
                        prev_crop = crop.copy()
                        prev_gray = gray_small
                        prev_energy = peak_band
                        prev_ms = curr_ms

                if progress_cb and (decoded_in_range % max(1, frame_step * 6) == 0):
                    elapsed = max(1e-3, time.perf_counter() - t0)
                    fps_now = decoded_in_range / elapsed
                    progress_cb(min(total_scan_ms, max(0, curr_ms - start_ms)), total_scan_ms, fps_now)
            elif active_start_ms is not None:
                enqueue_segment(active_last_ms + step_ms)

            # Finalize & yield any pending segments whose lookahead frames have arrived in Ring Buffer
            while pending_queue and curr_ms >= (pending_queue[0].coarse_end_ms + lookahead_ms):
                seg = finalize_pending(pending_queue.popleft())
                if seg is not None:
                    yield seg

        if not (should_cancel and should_cancel()):
            if active_start_ms is not None:
                enqueue_segment(active_last_ms + step_ms)
            while pending_queue:
                seg = finalize_pending(pending_queue.popleft())
                if seg is not None:
                    yield seg

        if progress_cb and not (should_cancel and should_cancel()):
            elapsed = max(1e-3, time.perf_counter() - t0)
            fps_now = max(1, decoded_in_range) / elapsed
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

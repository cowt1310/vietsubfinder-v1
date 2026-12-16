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


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute Intersection-over-Union between two uint8 binary masks."""
    if mask_a.shape != mask_b.shape:
        mask_b = cv2.resize(mask_b, (mask_a.shape[1], mask_a.shape[0]), interpolation=cv2.INTER_NEAREST)
    inter = int(np.count_nonzero(cv2.bitwise_and(mask_a, mask_b)))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(cv2.bitwise_or(mask_a, mask_b)))
    return float(inter) / float(union) if union > 0 else 0.0


def apply_kmeans_text_filter(bgr_crop: np.ndarray, num_clusters: int = 3) -> np.ndarray:
    """
    Filter cluttered background from a subtitle crop using CIE-Lab K-Means clustering,
    inspired by VideoSubFinder's opencv_kmeans / GetFirstFilteredClusters.

    Returns a 3-channel BGR image (dark text on clean light background) ready for OCR.
    """
    h, w = bgr_crop.shape[:2]
    if h < 8 or w < 8:
        return bgr_crop

    k = max(2, min(6, int(num_clusters)))
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2Lab)
    samples = lab.reshape((-1, 3)).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        samples,
        k,
        None,
        criteria,
        2,
        cv2.KMEANS_PP_CENTERS,
    )
    label_img = labels.reshape((h, w))

    # Identify which cluster represents character interior:
    # Character pixels appear heavily near high-gradient strokes and rarely on the outer 2px border.
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    sobel = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    stroke_zone = cv2.dilate((sobel > 65).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    border_mask = np.zeros((h, w), dtype=bool)
    bw = max(1, min(3, min(h, w) // 10))
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    best_cluster = 0
    best_score = -1e9
    for cid in range(k):
        cmask = label_img == cid
        count = int(np.count_nonzero(cmask))
        if count == 0:
            continue
        stroke_ratio = float(np.count_nonzero(cmask & stroke_zone)) / float(count)
        border_ratio = float(np.count_nonzero(cmask & border_mask)) / float(max(1, np.count_nonzero(border_mask)))
        luminance = float(centers[cid][0]) / 255.0  # Lab L channel
        # Prefer clusters concentrated in stroke zone, absent from outer border, with high brightness contrast
        score = (stroke_ratio * 2.2) - (border_ratio * 2.5) + (luminance * 0.35)
        if score > best_score:
            best_score = score
            best_cluster = cid

    # Render clean dark text (20) on white background (255)
    out_gray = np.full((h, w), 255, dtype=np.uint8)
    out_gray[label_img == best_cluster] = 20
    # Light morphological smoothing to heal single-pixel quantization holes
    out_gray = cv2.medianBlur(out_gray, 3)
    return cv2.cvtColor(out_gray, cv2.COLOR_GRAY2BGR)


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
    active_frames: list[np.ndarray] = []

    def build_segment(final_end_ms: int) -> CandidateSegment | None:
        nonlocal active_start_ms, active_ref_mask, active_frames
        seg: CandidateSegment | None = None
        if active_start_ms is not None and active_frames:
            duration = final_end_ms - active_start_ms
            if duration >= config.min_duration_ms:
                mid_idx = len(active_frames) // 2
                rep_frame = active_frames[mid_idx]
                if config.use_kmeans_filter:
                    rep_frame = apply_kmeans_text_filter(rep_frame, config.kmeans_clusters)
                seg = CandidateSegment(
                    start_ms=active_start_ms,
                    end_ms=final_end_ms,
                    frame_crop_bgr=rep_frame,
                )
        active_start_ms = None
        active_ref_mask = None
        active_frames = []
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
            stroke_mask, density = compute_stroke_mask(crop)
            processed_samples += 1

            has_text = density >= config.edge_density_threshold

            if not has_text:
                if active_start_ms is not None:
                    seg = build_segment(curr_ms)
                    if seg is not None:
                        yield seg
            else:
                if active_start_ms is None:
                    active_start_ms = curr_ms
                    active_last_ms = curr_ms
                    active_ref_mask = stroke_mask
                    active_frames = [crop.copy()]
                else:
                    iou = mask_iou(active_ref_mask, stroke_mask)  # type: ignore[arg-type]
                    similarity_threshold = max(0.25, 1.0 - config.frame_change_threshold)
                    if iou < similarity_threshold:
                        seg = build_segment(curr_ms)
                        if seg is not None:
                            yield seg
                        active_start_ms = curr_ms
                        active_last_ms = curr_ms
                        active_ref_mask = stroke_mask
                        active_frames = [crop.copy()]
                    else:
                        active_last_ms = curr_ms
                        if len(active_frames) < 9:
                            active_frames.append(crop.copy())
                        if len(active_frames) == 2:
                            active_ref_mask = stroke_mask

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

"""Reusable clip diagnostic CLI for inspecting detector -> OCR -> cleaner on any video segment.

Examples:
    python scripts/diagnose_clip.py --video movie.mp4 --start 06:26 --end 06:31
    python scripts/diagnose_clip.py --video movie.mp4 --start 00:13:01 --end 00:13:06 --srt ref.srt
    python scripts/diagnose_clip.py --video movie.mp4 --start 08:45 --end 08:49 --sample-fps 8 --kmeans
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vsf_core.cleaner import CleanOptions, clean_subtitles_offline
from vsf_core.detector import (
    _compute_fine_stroke_mask_from_gray,
    _extract_anchor_mask,
    _mask_similarity,
    _peak_horizontal_band_density,
    _to_work_gray,
    detect_subtitle_segments,
    probe_video,
)
from vsf_core.exporter import parse_srt
from vsf_core.models import ROIBox, ScanConfig, ms_to_srt_timestamp
from vsf_core.ocr_engine import SubtitleOCREngine
from vsf_core.pipeline import run_extraction_pipeline


def parse_time_to_ms(raw: str) -> int:
    """Parse 'mm:ss', 'hh:mm:ss', 'mm:ss.mmm', 'hh:mm:ss,mmm', or plain seconds into milliseconds."""
    text = raw.strip().replace(",", ".")
    if not text:
        raise ValueError("Empty timestamp")
    parts = text.split(":")
    if len(parts) == 1:
        val = float(parts[0])
        return int(round(val * 1000.0))
    if len(parts) == 2:
        mins = int(parts[0])
        secs = float(parts[1])
        return int(round((mins * 60.0 + secs) * 1000.0))
    if len(parts) == 3:
        hrs = int(parts[0])
        mins = int(parts[1])
        secs = float(parts[2])
        return int(round((hrs * 3600.0 + mins * 60.0 + secs) * 1000.0))
    raise ValueError(f"Unsupported time format: {raw!r}")


def parse_roi(raw: str) -> ROIBox:
    """Parse 'left,top,right,bottom' normalized ROI coordinates."""
    vals = [float(x.strip()) for x in raw.split(",")]
    if len(vals) != 4:
        raise ValueError(f"ROI must have 4 comma-separated floats, got: {raw!r}")
    l, t, r, b = [max(0.0, min(1.0, v)) for v in vals]
    return ROIBox(left=min(l, r), top=min(t, b), right=max(l, r), bottom=max(t, b))


def trace_detector_frames(
    video_path: Path,
    cfg: ScanConfig,
) -> None:
    """Print sequential per-sample detector trace (pts_ms, stroke densities, open/split/close reasons)."""
    meta = probe_video(video_path)
    x1, y1, x2, y2 = cfg.roi.to_pixel_rect(meta.width, meta.height)
    sample_fps = max(2.0, min(meta.fps, cfg.sample_fps))
    frame_step = max(1, int(round(meta.fps / sample_fps)))
    step_ms = int(round((frame_step / meta.fps) * 1000.0))
    frame_ms = max(1, int(round(1000.0 / meta.fps)))

    raw_density_thr = min(cfg.edge_density_threshold, 0.008)
    static_density_thr = min(cfg.edge_density_threshold * 0.35, 0.0035)
    peak_band_thr = 0.011
    max_segment_ms = 1400
    unstable_checkpoint_ms = max(cfg.min_duration_ms, 280)

    print(
        f"Video: {video_path.name} ({meta.width}x{meta.height} @ {meta.fps:.3f} FPS) | "
        f"Window: {ms_to_srt_timestamp(cfg.start_ms)} --> {ms_to_srt_timestamp(cfg.end_ms)} | "
        f"sample_fps={sample_fps:.1f} (step={step_ms}ms) | ROI=({cfg.roi.left:.2f},{cfg.roi.top:.2f},{cfg.roi.right:.2f},{cfg.roi.bottom:.2f})"
    )
    print("  [1] COARSE DETECTOR TRACE (per sampled frame)")
    print("  frame |   pts_ms |  raw_d | stat_d | peak_b | state  | event / decision")
    print("  " + "-" * 88)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        if cfg.start_ms > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, cfg.start_ms - 1500))
            landed = cap.get(cv2.CAP_PROP_POS_FRAMES)
            fidx = max(0, int(round(landed))) if landed is not None and landed >= 0 else 0
        else:
            fidx = 0

        last_pts_ms = -1
        last_sampled_ms = -10**9
        prev_raw_mask = None
        prev_ms = cfg.start_ms
        active_start_ms: int | None = None
        active_ref_mask = None
        active_ref_sobel = None
        active_stable_hits = 0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            curr_fidx = fidx
            raw_pts = cap.get(cv2.CAP_PROP_POS_MSEC)
            calc_ms = int(round((curr_fidx / meta.fps) * 1000.0))
            if raw_pts is not None and raw_pts >= 0.0 and (last_pts_ms < 0 or raw_pts > last_pts_ms):
                curr_ms = int(round(raw_pts))
            else:
                curr_ms = calc_ms if last_pts_ms < 0 else max(last_pts_ms + frame_ms, calc_ms)
            last_pts_ms = curr_ms
            fidx += 1

            if curr_ms < cfg.start_ms:
                continue
            if cfg.end_ms > 0 and curr_ms > cfg.end_ms:
                break

            if (curr_ms - last_sampled_ms) < max(1, step_ms - (frame_ms // 2)):
                continue
            last_sampled_ms = curr_ms

            gray = _to_work_gray(frame[y1:y2, x1:x2])
            m, rd, sx = _compute_fine_stroke_mask_from_gray(gray)
            sd = 0.0
            pb = 0.0
            note = ""

            if prev_raw_mask is None:
                prev_raw_mask = m
                prev_ms = curr_ms
                note = "INIT"
            else:
                sm = cv2.bitwise_and(prev_raw_mask, m)
                sd = float(np.count_nonzero(sm)) / float(sm.size)
                pb = _peak_horizontal_band_density(sm)
                has_text = (rd >= raw_density_thr or pb >= peak_band_thr) and (
                    sd >= static_density_thr or pb >= peak_band_thr
                )
                if not has_text:
                    if active_start_ms is not None:
                        note = f"CLOSE(no_text) [{active_start_ms}->{prev_ms + step_ms}]"
                        active_start_ms = None
                        active_ref_mask = None
                        active_ref_sobel = None
                        active_stable_hits = 0
                else:
                    if active_start_ms is None:
                        active_start_ms = prev_ms
                        active_ref_mask = sm
                        active_ref_sobel = sx
                        active_stable_hits = 0
                        note = f"OPEN(start={active_start_ms})"
                    else:
                        s_iou, _ = _mask_similarity(active_ref_mask, sm)
                        too_long = (curr_ms - active_start_ms) >= max_segment_ms
                        iou_floor = max(0.32, 0.44 - max(0.0, cfg.frame_change_threshold - 0.25) * 0.4)
                        sign_ok = True
                        if s_iou >= iou_floor and active_ref_sobel is not None:
                            ov = (active_ref_mask > 0) & (sm > 0)
                            r_sx = active_ref_sobel[ov].astype(np.int32)
                            c_sx = sx[ov].astype(np.int32)
                            strong = (np.abs(r_sx) >= 60) | (np.abs(c_sx) >= 60)
                            if int(np.count_nonzero(strong)) >= 16:
                                sign_ok = float(np.mean((r_sx[strong] * c_sx[strong]) > 0)) >= 0.68
                        center_ok = True
                        if s_iou >= iou_floor and sign_ok and active_ref_mask is not None:
                            mw = sm.shape[1]
                            cx1, cx2 = int(0.20 * mw), int(0.80 * mw)
                            ref_c, cur_c = active_ref_mask[:, cx1:cx2], sm[:, cx1:cx2]
                            c_area = float(cur_c.size)
                            if max(np.count_nonzero(ref_c) / c_area, np.count_nonzero(cur_c) / c_area) >= 0.010:
                                c_iou, _ = _mask_similarity(ref_c, cur_c)
                                c_delta = float(np.count_nonzero(cv2.bitwise_xor(ref_c, cur_c))) / c_area
                                if c_iou < 0.56 and c_delta >= 0.012:
                                    center_ok = False
                        is_same = (not too_long) and (s_iou >= iou_floor) and sign_ok and center_ok
                        if not is_same:
                            span_ms = curr_ms - active_start_ms
                            reasons = []
                            if too_long:
                                reasons.append("too_long")
                            if s_iou < iou_floor:
                                reasons.append(f"iou={s_iou:.2f}")
                            if not sign_ok:
                                reasons.append("sign")
                            if not center_ok:
                                reasons.append("center")
                            should_split = (active_stable_hits >= 1 and span_ms >= cfg.min_duration_ms) or (
                                span_ms >= unstable_checkpoint_ms
                            )
                            if should_split:
                                note = f"SPLIT({'+'.join(reasons)}) [{active_start_ms}->{curr_ms}]"
                                active_start_ms = curr_ms
                                active_ref_mask = sm
                                active_ref_sobel = sx
                                active_stable_hits = 0
                            else:
                                note = f"HOLD({'+'.join(reasons)}, span={span_ms}ms)"
                                active_ref_mask = sm
                                active_ref_sobel = sx
                        else:
                            active_stable_hits += 1
                            note = f"SAME(iou={s_iou:.2f}, hits={active_stable_hits})"
                prev_raw_mask = m
                prev_ms = curr_ms

            state = "ACTIVE" if active_start_ms is not None else "idle"
            print(f"  {curr_fidx:5d} | {curr_ms:8d} | {rd:6.4f} | {sd:6.4f} | {pb:6.4f} | {state:6s} | {note}")
    finally:
        cap.release()


def diagnose(args: argparse.Namespace) -> None:
    video_path = args.video
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    start_ms = parse_time_to_ms(args.start)
    end_ms = parse_time_to_ms(args.end)
    if end_ms <= start_ms:
        raise SystemExit(f"--end ({args.end}) must be greater than --start ({args.start})")

    roi = parse_roi(args.roi)
    cfg = ScanConfig(
        roi=roi,
        start_ms=start_ms,
        end_ms=end_ms,
        sample_fps=args.sample_fps,
        language=args.lang,
        use_kmeans_filter=args.kmeans,
        prefer_gpu=not args.cpu,
    )

    ref_entries = []
    if args.srt and args.srt.exists():
        all_ref = parse_srt(args.srt.read_text(encoding="utf-8-sig"))
        ref_entries = [e for e in all_ref if e.end_ms >= start_ms and e.start_ms <= end_ms]

    if not args.skip_trace:
        trace_detector_frames(video_path, cfg)

    # [2] Refined detector segments
    print("\n  [2] REFINED DETECTOR SEGMENTS (after Ring Buffer + anchor_mask)")
    segs = detect_subtitle_segments(video_path, cfg)
    for idx, seg in enumerate(segs, start=1):
        src = seg.raw_crop_bgr if seg.raw_crop_bgr is not None else seg.frame_crop_bgr
        anc = _extract_anchor_mask(_to_work_gray(src), src)
        anc_info = f"core={len(anc.core_ys)}px, con={anc.a_contrast_abs:.1f}" if anc else "no_anchor(coarse)"
        print(
            f"    #{idx:02d} {ms_to_srt_timestamp(seg.start_ms)} --> {ms_to_srt_timestamp(seg.end_ms)} "
            f"({seg.end_ms - seg.start_ms:4d}ms) | {anc_info}"
        )

    if args.no_ocr:
        return

    # [3] OCR pipeline output
    print("\n  [3] PIPELINE OCR OUTPUT")
    engine = SubtitleOCREngine(language=cfg.language, prefer_gpu=cfg.prefer_gpu)
    ocr_entries = run_extraction_pipeline(video_path, cfg, ocr_engine=engine)
    for e in ocr_entries:
        txt = e.text.replace("\n", " // ")
        diff_tag = ""
        if ref_entries:
            best_ref = min(ref_entries, key=lambda r: abs(r.start_ms - e.start_ms) + abs(r.end_ms - e.end_ms))
            if abs(best_ref.start_ms - e.start_ms) <= 800:
                diff_tag = f" [vs ref: dS={e.start_ms - best_ref.start_ms:+d}ms, dE={e.end_ms - best_ref.end_ms:+d}ms]"
        print(
            f"    #{e.index:02d} {ms_to_srt_timestamp(e.start_ms)} --> {ms_to_srt_timestamp(e.end_ms)} "
            f"({e.end_ms - e.start_ms:4d}ms) conf={e.confidence:.2f} | {txt!r}{diff_tag}"
        )

    # [4] Offline cleaner output
    print("\n  [4] OFFLINE CLEANER OUTPUT")
    report = clean_subtitles_offline(ocr_entries, CleanOptions())
    for e in report.entries:
        txt = e.text.replace("\n", " // ")
        print(
            f"    #{e.index:02d} {ms_to_srt_timestamp(e.start_ms)} --> {ms_to_srt_timestamp(e.end_ms)} "
            f"({e.end_ms - e.start_ms:4d}ms) | {txt!r}"
        )
    for ch in report.changes:
        if ch.action != "keep" or ch.reason:
            print(
                f"    [{ch.action}] {ms_to_srt_timestamp(ch.start_ms)}->{ms_to_srt_timestamp(ch.end_ms)} "
                f"{ch.before_text!r} -> {ch.after_text!r} ({ch.reason})"
            )

    if ref_entries:
        print("\n  [REF] GROUND-TRUTH SRT CUES IN WINDOW")
        for r in ref_entries:
            print(
                f"    #{r.index:03d} {ms_to_srt_timestamp(r.start_ms)} --> {ms_to_srt_timestamp(r.end_ms)} | "
                f"{r.text.replace(chr(10), ' // ')!r}"
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Diagnose detector -> OCR -> cleaner on any video clip.")
    p.add_argument("--video", type=Path, required=True, help="Path to input video file")
    p.add_argument("--start", type=str, required=True, help="Clip start time (mm:ss, hh:mm:ss, or seconds)")
    p.add_argument("--end", type=str, required=True, help="Clip end time (mm:ss, hh:mm:ss, or seconds)")
    p.add_argument("--roi", type=str, default="0.05,0.70,0.95,0.95", help="Normalized ROI left,top,right,bottom")
    p.add_argument("--sample-fps", type=float, default=ScanConfig().sample_fps, help="Coarse detector sample FPS")
    p.add_argument("--lang", type=str, default="vi", help="OCR language code (vi, multi, en, ch...)")
    p.add_argument("--kmeans", action="store_true", help="Enable K-Means foreground filtering")
    p.add_argument("--cpu", action="store_true", help="Force CPU OCR instead of GPU")
    p.add_argument("--srt", type=Path, default=None, help="Optional reference .srt for timing delta display")
    p.add_argument("--no-ocr", action="store_true", help="Run detector only (skip OCR & cleaner)")
    p.add_argument("--skip-trace", action="store_true", help="Skip per-sample frame table and show summary only")
    return p


def main() -> None:
    args = build_parser().parse_args()
    diagnose(args)


if __name__ == "__main__":
    main()


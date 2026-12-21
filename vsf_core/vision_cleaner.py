"""
Hybrid AI Vision subtitle cleaner using numbered RGB contact-sheet image strips.

Preserves untouched color subtitle crops in lightweight RAM JPEG (~12 KB/line),
identifies low-confidence / garbled OCR cues, stitches up to 16 strips into a single
high-contrast numbered contact sheet (#1..#16), and asks Gemini / OpenAI-compatible
Vision models to read the original pixels directly with 100% timestamp preservation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any, Callable
import cv2
import numpy as np

from vsf_core.ai_cleaner import (
    AI_STYLE_PROFILES,
    DEFAULT_GEMINI_MODELS,
    AICleanerConfig,
    FatalAIConfigError,
    _call_gemini_batch,
    _call_openai_compat_batch,
    _cancellable_sleep,
    ai_change_is_safe,
    proofread_subtitles_with_ai,
)
from vsf_core.cleaner import CleanChange, CleanReport, vietnamese_cleanliness_score
from vsf_core.models import ROIBox, SubtitleEntry

_VISION_SYSTEM_PROMPT = """Bạn là chuyên gia đọc phụ đề phim (Hardsub Vision OCR) siêu chính xác.
Đầu vào là MỘT tấm ảnh ghép dọc gồm nhiều dải phụ đề màu gốc, mỗi dải có số thứ tự đánh dấu màu vàng ở cột bên trái (#1, #2, ..., #N) và vạch ngăn màu xanh dương giữa các hàng.

Quy tắc bắt buộc:
1. Nhìn trực tiếp từng dải ảnh màu gốc theo ĐÚNG số thứ tự #1 đến #N và chép lại chính xác câu phụ đề xuất hiện trong dải đó.
2. Gõ chuẩn dấu câu, chính tả, tách từ tự nhiên, giữ đúng dấu ba chấm "..." nếu trên ảnh có "...", và giữ nguyên ngôn ngữ gốc (không dịch).
3. Nếu một dải ảnh KHÔNG có phụ đề, chỉ có nhiễu nền, hoặc chỉ chứa logo/watermark/tên miền web phim (ví dụ "Vietsub bởi...", "Subteam...") -> đặt "drop": true và "text": "".
4. Nếu một dải vừa có câu thoại vừa dính watermark web phim -> chỉ giữ câu thoại, bỏ watermark.
5. KHÔNG được bỏ sót hoặc gộp số id. Trả về ĐÚNG đủ N phần tử theo thứ tự id từ 1 đến N.
6. Chỉ trả về duy nhất một mảng JSON hợp lệ theo mẫu:
[{"id": 1, "text": "câu phụ đề đọc từ dải #1", "drop": false}]"""


def build_vision_system_prompt(config: AICleanerConfig) -> str:
    """Compose the Vision OCR system prompt from generic core rules + optional profile/custom notes."""
    parts = [_VISION_SYSTEM_PROMPT]
    profile_rule = AI_STYLE_PROFILES.get(config.style_profile, ("", ""))[1].strip()
    if profile_rule:
        parts.append(profile_rule)
    custom = config.custom_instructions.strip()
    if custom:
        parts.append(f"Ghi chú riêng cho phim hiện tại:\n{custom}")
    return "\n\n".join(parts)


def encode_crop_jpeg(
    bgr_img: np.ndarray | None,
    max_width: int = 960,
    quality: int = 88,
) -> bytes | None:
    """Compress a BGR subtitle crop into lightweight JPEG bytes (~10-15 KB) for RAM caching."""
    if bgr_img is None or bgr_img.size == 0:
        return None
    h, w = bgr_img.shape[:2]
    if h < 4 or w < 4:
        return None
    img = bgr_img
    if w > max_width:
        scale = float(max_width) / float(w)
        img = cv2.resize(img, (max_width, max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def extract_missing_crops_from_video(
    entries: list[SubtitleEntry],
    video_path: str | Path,
    roi: ROIBox,
    max_width: int = 960,
) -> int:
    """
    Fill missing `crop_jpeg` on entries by seeking once through `video_path` at each cue's midpoint.
    Enables Hybrid Vision even when the user loaded an existing Video + imported .SRT!
    """
    missing = [e for e in entries if e.crop_jpeg is None]
    if not missing:
        return 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    extracted = 0
    try:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if frame_w < 16 or frame_h < 16:
            return 0
        x1, y1, x2, y2 = roi.to_pixel_rect(frame_w, frame_h)

        for entry in missing:
            mid_ms = (entry.start_ms + max(entry.start_ms, entry.end_ms)) // 2
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, mid_ms))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            crop = frame[y1:y2, x1:x2]
            jpg = encode_crop_jpeg(crop, max_width=max_width)
            if jpg is not None:
                entry.crop_jpeg = jpg
                extracted += 1
    finally:
        cap.release()
    return extracted


def is_isolated_single_letter_cue(entry: SubtitleEntry, max_duration_ms: int = 1200) -> bool:
    """
    Detect brief isolated 1-letter cues (e.g. 'À', 'A.', 'Ạ', 'Ơ.') that frequently arise
    from background noise rather than real dialogue (preserves 2+ letter words like 'Ai?', 'Ta', 'Đi').
    """
    letters = [ch for ch in entry.text if ch.isalpha()]
    if len(letters) != 1:
        return False
    dur = max(0, entry.end_ms - entry.start_ms)
    return dur <= max_duration_ms or entry.confidence < 0.92


def is_suspect_for_vision(
    entry: SubtitleEntry,
    cleanliness_threshold: float = 0.90,
    confidence_threshold: float = 0.85,
) -> bool:
    """
    Return True when an OCR subtitle cue is noisy, glued, garbled, brief 1-letter noise,
    or low-confidence and therefore benefits from AI Vision re-reading / Visual QC review.
    """
    if not entry.text.strip():
        return True
    if is_isolated_single_letter_cue(entry):
        return True
    if entry.confidence < confidence_threshold:
        return True
    if vietnamese_cleanliness_score(entry.text) < cleanliness_threshold:
        return True
    return False


def build_contact_sheet_jpeg(
    items: list[tuple[int, bytes]],
    target_width: int = 960,
    quality: int = 88,
) -> bytes:
    """
    Stitch `(local_id, crop_jpeg)` subtitle strips vertically into one numbered contact sheet.

    Layout:
      - Left badge column (76px): dark charcoal background + bright yellow bold `#1`..`#N`.
      - Right strip column (`target_width`): untouched color RGB subtitle crop scaled cleanly.
      - Crisp 3px cyan horizontal divider between every row to prevent cross-row bleeding.
    """
    if not items:
        raise ValueError("Danh sách ảnh ghép không được rỗng.")

    gutter_w = 76
    divider_h = 3
    total_w = gutter_w + target_width
    bg_color = (20, 14, 11)  # Deep dark BGR (#0b0e14)
    gutter_bg = (39, 24, 17)  # Dark slate BGR (#111827)
    divider_bgr = (248, 189, 56)  # Cyan #38bdf8 in BGR
    label_bgr = (60, 230, 255)  # High-contrast yellow in BGR

    rows: list[np.ndarray] = []

    for local_id, jpg_bytes in items:
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            img = np.full((56, 320, 3), bg_color, dtype=np.uint8)

        ih, iw = img.shape[:2]
        # Scale proportionally to fit width <= target_width and height in [44 .. 116] px
        scale = min(float(target_width) / float(max(1, iw)), 116.0 / float(max(1, ih)))
        if ih * scale < 44.0 and iw * (44.0 / float(max(1, ih))) <= target_width:
            scale = 44.0 / float(max(1, ih))
        new_w = max(8, min(target_width, int(round(iw * scale))))
        new_h = max(36, min(116, int(round(ih * scale))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

        row_h = max(52, new_h + 8)
        row_canvas = np.full((row_h, total_w, 3), bg_color, dtype=np.uint8)
        # Left badge gutter + vertical cyan border
        row_canvas[:, :gutter_w] = gutter_bg
        row_canvas[:, gutter_w - 2 : gutter_w] = divider_bgr

        # Draw centered bold yellow label "#1", "#2", ...
        label = f"#{local_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.72 if local_id < 10 else 0.64
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 2)
        tx = max(4, (gutter_w - 2 - tw) // 2)
        ty = (row_h + th) // 2
        cv2.putText(row_canvas, label, (tx, ty), font, font_scale, label_bgr, 2, cv2.LINE_AA)

        # Center crop horizontally & vertically inside the right strip region
        y_off = (row_h - new_h) // 2
        x_off = gutter_w + (target_width - new_w) // 2
        row_canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
        rows.append(row_canvas)

    # Assemble vertically with 3px cyan dividers between rows
    total_h = sum(r.shape[0] for r in rows) + divider_h * max(0, len(rows) - 1)
    sheet = np.full((total_h, total_w, 3), divider_bgr, dtype=np.uint8)
    y_cursor = 0
    for idx, r_img in enumerate(rows):
        rh = r_img.shape[0]
        sheet[y_cursor : y_cursor + rh, :] = r_img
        y_cursor += rh + (divider_h if idx + 1 < len(rows) else 0)

    ok, encoded = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Không thể nén ảnh ghép Contact Sheet JPEG.")
    return encoded.tobytes()


def proofread_subtitles_with_hybrid_vision(
    entries: list[SubtitleEntry],
    config: AICleanerConfig,
    mode: str = "hybrid",  # "hybrid" | "vision_all" | "text_only"
    polish_rest_with_text: bool = True,
    video_path: str | Path | None = None,
    roi: ROIBox | None = None,
    vision_batch_size: int = 16,
    progress_cb: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> CleanReport:
    """
    Two-tier Hybrid AI Vision cleaner:
      - `mode="text_only"`: delegates directly to `proofread_subtitles_with_ai`.
      - `mode="hybrid"`: selects suspect (low-confidence/noisy/garbled) cues, stitches their
        untouched color RGB crops into numbered contact sheets (16 rows/image), re-reads them
        with Vision AI, and optionally polishes the remaining clean cues with 1 lightweight text pass.
      - `mode="vision_all"`: sends color contact sheets for ALL cues to Vision AI (~99% accuracy).
    """
    if not entries:
        return CleanReport(entries=[], changes=[])

    if mode == "text_only":
        return proofread_subtitles_with_ai(
            entries=entries,
            config=config,
            progress_cb=progress_cb,
            should_cancel=should_cancel,
        )

    # 1. Decide which entries go to Vision AI
    if mode == "vision_all":
        candidate_indices = list(range(len(entries)))
    else:
        candidate_indices = [i for i, e in enumerate(entries) if is_suspect_for_vision(e)]

    # 2. Fill missing crops from video if user opened Video + imported .SRT
    if candidate_indices and video_path is not None and roi is not None:
        missing_targets = [entries[i] for i in candidate_indices if entries[i].crop_jpeg is None]
        if missing_targets:
            if progress_cb:
                progress_cb(0, 1, f"Đang cắt {len(missing_targets)} ảnh màu gốc từ video...")
            extract_missing_crops_from_video(missing_targets, video_path, roi)

    vision_indices = [i for i in candidate_indices if entries[i].crop_jpeg is not None]
    warnings: list[str] = []

    # Graceful fallback if no images are available at all (e.g. .SRT imported without opening video)
    if not vision_indices and candidate_indices:
        warnings.append(
            "ℹ️ Chưa có ảnh màu gốc trong RAM (hãy quét lại hoặc mở kèm file Video gốc) — tự chuyển sang chế độ AI Văn bản."
        )
        fallback_rep = proofread_subtitles_with_ai(
            entries=entries,
            config=config,
            progress_cb=progress_cb,
            should_cancel=should_cancel,
        )
        fallback_rep.warnings = warnings + fallback_rep.warnings
        return fallback_rep

    # 3. Compute total progress steps (Vision sheets + optional text batches)
    v_batch = max(4, min(20, int(vision_batch_size)))
    total_vision_batches = (len(vision_indices) + v_batch - 1) // v_batch if vision_indices else 0

    will_run_text_rest = (mode == "hybrid") and polish_rest_with_text
    prelim_rest_count = len(entries) - len(vision_indices) if will_run_text_rest else 0
    t_batch_size = max(5, min(80, int(config.batch_size)))
    est_text_batches = (prelim_rest_count + t_batch_size - 1) // t_batch_size if prelim_rest_count > 0 else 0
    total_steps = max(1, total_vision_batches + est_text_batches)

    active_model = [config.model.strip() or (DEFAULT_GEMINI_MODELS[0] if config.provider == "gemini" else "qwen2.5vl:7b")]

    # Map orig_idx -> (new_text, drop_flag, reason_tag)
    vision_decisions: dict[int, tuple[str, bool]] = {}
    fatal_config_error = False

    # 4. Run Contact-Sheet Vision batches. Gemini: one worker per API key (each key keeps its own
    # inter-batch pacing), so 5 keys read ~5 sheets at once. Other providers (often a local
    # Ollama) stay sequential.
    n_workers = 1
    if config.provider == "gemini":
        n_workers = max(1, min(len(config.api_keys), total_vision_batches))
    state_lock = threading.Lock()
    stop_flag = [False]  # set on cancel or fatal config error
    done_count = [0]

    def _run_sheet(vb_idx: int, key_cursor: list[int]) -> None:
        nonlocal fatal_config_error
        chunk_indices = vision_indices[vb_idx * v_batch : (vb_idx + 1) * v_batch]
        if progress_cb:
            progress_cb(
                done_count[0] + 1,
                total_steps,
                f"👁 AI Vision đang đọc ảnh ghép {vb_idx + 1}/{total_vision_batches} ({len(chunk_indices)} câu — {active_model[0]})...",
            )

        sheet_items: list[tuple[int, bytes]] = []
        for local_id, orig_idx in enumerate(chunk_indices, start=1):
            jpg = entries[orig_idx].crop_jpeg
            assert jpg is not None
            sheet_items.append((local_id, jpg))

        contact_jpeg = build_contact_sheet_jpeg(sheet_items)
        user_prompt = (
            f"Ngôn ngữ phụ đề chính: {config.language_hint}.\n"
            f"Hãy đọc chính xác {len(chunk_indices)} dải phụ đề đánh số từ #1 đến #{len(chunk_indices)} trong ảnh ghép đính kèm "
            f"và trả về đúng {len(chunk_indices)} phần tử JSON theo id từ 1 đến {len(chunk_indices)}."
        )

        try:
            if config.provider == "gemini":
                ai_items = _call_gemini_batch(
                    batch_payload=[],
                    config=config,
                    key_cursor=key_cursor,
                    active_model=active_model,
                    notices=warnings,
                    should_cancel=should_cancel,
                    status_cb=(lambda msg: progress_cb(done_count[0] + 1, total_steps, msg)) if progress_cb else None,
                    image_jpeg=contact_jpeg,
                    system_prompt=build_vision_system_prompt(config),
                    user_prompt_override=user_prompt,
                )
            else:
                ai_items = _call_openai_compat_batch(
                    batch_payload=[],
                    config=config,
                    key_cursor=key_cursor,
                    image_jpeg=contact_jpeg,
                    system_prompt=build_vision_system_prompt(config),
                    user_prompt_override=user_prompt,
                    should_cancel=should_cancel,
                )

            by_id: dict[int, dict[str, Any]] = {}
            for obj in ai_items:
                try:
                    by_id[int(obj["id"])] = obj
                except (KeyError, TypeError, ValueError):
                    continue

            with state_lock:
                for local_id, orig_idx in enumerate(chunk_indices, start=1):
                    ai_obj = by_id.get(local_id)
                    if ai_obj is None:
                        continue
                    drop_flag = bool(ai_obj.get("drop", False))
                    new_text = str(ai_obj.get("text", "")).strip()
                    orig_text = entries[orig_idx].text
                    if not ai_change_is_safe(orig_text, new_text, drop_flag, has_image=True):
                        new_text, drop_flag = orig_text, False  # keep the clean OCR line as-is
                    vision_decisions[orig_idx] = (new_text, drop_flag or not new_text)

        except FatalAIConfigError as exc:
            with state_lock:
                if not fatal_config_error:
                    warnings.append(str(exc))
                fatal_config_error = True
                stop_flag[0] = True
        except Exception as exc:
            warnings.append(f"Ảnh ghép Vision {vb_idx + 1}/{total_vision_batches} giữ nguyên bản gốc do lỗi: {exc}")
        finally:
            with state_lock:
                done_count[0] += 1

    def _worker(worker_idx: int) -> None:
        # Each worker starts on its own key; _call_gemini_batch still rotates to other keys on 429/403.
        key_cursor = [worker_idx]
        for n, vb_idx in enumerate(range(worker_idx, total_vision_batches, n_workers)):
            if stop_flag[0]:
                return
            if should_cancel and should_cancel():
                stop_flag[0] = True
                return
            if n > 0 and config.provider == "gemini" and config.inter_batch_delay_sec > 0:
                if _cancellable_sleep(float(config.inter_batch_delay_sec), should_cancel):
                    stop_flag[0] = True
                    return
            _run_sheet(vb_idx, key_cursor)

    if total_vision_batches:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for fut in [pool.submit(_worker, w) for w in range(n_workers)]:
                fut.result()
        if stop_flag[0] and not fatal_config_error:
            warnings.append("Đã dừng AI Vision giữa chừng theo yêu cầu.")

    # 5. Optional lightweight AI Text polish on remaining cues that Vision didn't already process
    text_decisions: dict[int, tuple[str, bool]] = {}
    if will_run_text_rest and not fatal_config_error and not (should_cancel and should_cancel()):
        rest_indices = [i for i in range(len(entries)) if i not in vision_decisions]
        if rest_indices:
            rest_entries = [entries[i] for i in rest_indices]
            rest_cfg = AICleanerConfig(
                provider=config.provider,
                api_keys=list(config.api_keys),
                model=active_model[0],
                base_url=config.base_url,
                batch_size=config.batch_size,
                language_hint=config.language_hint,
                style_profile=config.style_profile,
                custom_instructions=config.custom_instructions,
                timeout_sec=config.timeout_sec,
                max_transient_retries=config.max_transient_retries,
                retry_delay_sec=config.retry_delay_sec,
                inter_batch_delay_sec=config.inter_batch_delay_sec,
            )

            def _rest_progress(cur: int, tot: int, msg: str) -> None:
                if progress_cb:
                    progress_cb(total_vision_batches + cur, total_vision_batches + tot, f"📝 Soát dấu phần còn lại: {msg}")

            text_rep = proofread_subtitles_with_ai(
                entries=rest_entries,
                config=rest_cfg,
                progress_cb=_rest_progress,
                should_cancel=should_cancel,
            )
            if text_rep.used_model:
                active_model[0] = text_rep.used_model
            warnings.extend(text_rep.warnings)

            # Map back 1-to-1 using text_rep.changes (guaranteed same order & length as rest_entries)
            for orig_idx, ch in zip(rest_indices, text_rep.changes):
                if ch.action == "removed":
                    text_decisions[orig_idx] = ("", True)
                elif ch.action == "edited":
                    text_decisions[orig_idx] = (ch.after_text, False)

    # 6. Assemble final entries & chronological diff changes
    out_entries: list[SubtitleEntry] = []
    changes: list[CleanChange] = []
    removed_count = 0
    edited_count = 0

    for idx, orig in enumerate(entries):
        if idx in vision_decisions:
            new_text, drop_flag = vision_decisions[idx]
            if drop_flag or not new_text:
                removed_count += 1
                changes.append(
                    CleanChange("removed", orig.start_ms, orig.end_ms, orig.text, "", "👁 AI Vision xóa rác/trống")
                )
                continue
            out_entries.append(
                SubtitleEntry(len(out_entries) + 1, orig.start_ms, orig.end_ms, new_text, 0.99, orig.crop_jpeg)
            )
            if new_text != orig.text:
                edited_count += 1
                changes.append(
                    CleanChange("edited", orig.start_ms, orig.end_ms, orig.text, new_text, "👁 AI Vision đọc ảnh gốc")
                )
            else:
                changes.append(CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, new_text, "Giữ nguyên"))
        elif idx in text_decisions:
            new_text, drop_flag = text_decisions[idx]
            if drop_flag or not new_text:
                removed_count += 1
                changes.append(CleanChange("removed", orig.start_ms, orig.end_ms, orig.text, "", "AI loại bỏ dòng rác"))
                continue
            out_entries.append(
                SubtitleEntry(
                    len(out_entries) + 1, orig.start_ms, orig.end_ms, new_text, orig.confidence, orig.crop_jpeg
                )
            )
            if new_text != orig.text:
                edited_count += 1
                changes.append(CleanChange("edited", orig.start_ms, orig.end_ms, orig.text, new_text, "AI sửa chính tả"))
            else:
                changes.append(CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, new_text, "Giữ nguyên"))
        else:
            out_entries.append(
                SubtitleEntry(
                    len(out_entries) + 1, orig.start_ms, orig.end_ms, orig.text, orig.confidence, orig.crop_jpeg
                )
            )
            changes.append(CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, orig.text, "Giữ nguyên"))

    return CleanReport(
        entries=out_entries,
        changes=changes,
        removed_count=removed_count,
        merged_count=0,
        edited_count=edited_count,
        kept_count=len(out_entries),
        warnings=warnings,
        used_model=active_model[0],
    )

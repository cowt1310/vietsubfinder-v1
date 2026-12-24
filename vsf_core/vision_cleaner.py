"""
AI Vision subtitle cleaner: an AI reads the subtitles once more from their pictures.

Keeps the untouched colour crop of every line in RAM (JPEG, ~55 KB) and sends them all: to Gemini one sharp
picture per line, to OpenAI-compatible servers (which may take only one picture) a numbered contact sheet of up
to 16 lines. The letters of a line that the scan is certain of never change, those of a line that reads well only
when the AI says the same after a second look; timestamps never change.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import threading
from typing import Callable
import unicodedata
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
    Verdict,
    build_ai_report,
    judge_ai_answers,
    parse_answers,
    proofread_subtitles_with_ai,
    take_dots,
)
from vsf_core.cleaner import DOUBT, CleanReport, read_clearly, vietnamese_cleanliness_score
from vsf_core.models import ROIBox, SubtitleEntry
from vsf_core.original_detector import ABOVE

_ONE_PICTURE_PER_LINE = "Đầu vào là N ảnh phụ đề màu gốc, mỗi ảnh là một dải, ngay trước mỗi ảnh có ghi số thứ tự của nó (#1, #2, ..., #N)."
_ONE_SHEET = (
    "Đầu vào là MỘT tấm ảnh ghép dọc gồm nhiều dải phụ đề màu gốc, mỗi dải có số thứ tự đánh dấu màu vàng ở cột bên trái "
    "(#1, #2, ..., #N) và vạch ngăn màu xanh dương giữa các hàng."
)
_VISION_SYSTEM_PROMPT = """Bạn là chuyên gia đọc phụ đề phim (Hardsub Vision OCR) siêu chính xác.
{layout}

Quy tắc bắt buộc:
1. Nhìn trực tiếp từng dải ảnh màu gốc theo ĐÚNG số thứ tự #1 đến #N và chép lại chính xác câu phụ đề xuất hiện trong dải đó. Nhìn kỹ từng dấu (sắc, huyền, hỏi, ngã, nặng, mũ, móc): chép đúng dấu thấy trên ảnh, không đoán theo nghĩa. Dòng chữ Trung Quốc là bản gốc, không chép.
2. Gõ chuẩn dấu câu, chính tả, tách từ tự nhiên, giữ đúng dấu ba chấm "..." nếu trên ảnh có "...", KHÔNG thêm dấu chấm/phẩy cuối câu nếu trên ảnh không có, và giữ nguyên ngôn ngữ gốc (không dịch).
3. Nếu một dải ảnh KHÔNG có phụ đề, chỉ có nhiễu nền, hoặc chỉ chứa logo/watermark/tên miền web phim (ví dụ "Vietsub bởi...", "Subteam...") -> đặt "drop": true và "text": "". Có chữ phụ đề nhưng không đọc được -> "drop": false và "text": "".
4. Nếu một dải vừa có câu thoại vừa dính watermark web phim -> chỉ giữ câu thoại, bỏ watermark.
5. KHÔNG được bỏ sót hoặc gộp số id. Trả về ĐÚNG đủ N phần tử theo thứ tự id từ 1 đến N.
6. Chỉ trả về duy nhất một mảng JSON hợp lệ theo mẫu:
[{"id": 1, "text": "câu phụ đề đọc từ dải #1", "drop": false}]"""

_SECOND_LOOK_PROMPT = """Bạn là chuyên gia soi dấu tiếng Việt trên ảnh phụ đề phim.
{layout}
Mỗi dải có hai cách đọc chỉ khác nhau vài chữ hoặc vài dấu. Phóng to chỗ khác nhau, nhìn hình dạng nét chữ và dấu trên ảnh rồi chọn cách đọc ĐÚNG VỚI ẢNH, không chọn theo nghĩa.
Chỉ trả về một mảng JSON đủ N phần tử, "text" là nguyên văn cách đọc được chọn, để "" nếu ảnh không đủ rõ:
[{"id": 1, "text": "cách đọc đúng với dải #1"}]"""


def build_vision_system_prompt(config: AICleanerConfig) -> str:
    """Compose the Vision OCR system prompt from generic core rules + optional profile/custom notes."""
    parts = [_with_layout(_VISION_SYSTEM_PROMPT, config)]
    profile_rule = AI_STYLE_PROFILES.get(config.style_profile, ("", ""))[1].strip()
    if profile_rule:
        parts.append(profile_rule)
    custom = config.custom_instructions.strip()
    if custom:
        parts.append(f"Ghi chú riêng cho phim hiện tại:\n{custom}")
    return "\n\n".join(parts)


def _with_layout(prompt: str, config: AICleanerConfig) -> str:
    return prompt.replace("{layout}", _ONE_PICTURE_PER_LINE if config.provider == "gemini" else _ONE_SHEET)


def encode_crop_jpeg(
    bgr_img: np.ndarray | None,
    max_width: int = 1920,
    quality: int = 90,
) -> bytes | None:
    """
    Compress a BGR subtitle crop into JPEG bytes (~55 KB) for RAM caching.

    The accents of a 1080p film are 4 to 8 pixels high: at half the size an AI takes "Âm" for "Ấm".
    """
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


def crop_of_cue(frame: np.ndarray, roi: ROIBox, text: str) -> np.ndarray:
    """The region of `frame`, higher for a `text` of two rows: these grow upwards, out of a region that fits one."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = roi.to_pixel_rect(width, height)
    if "\n" in text.strip():
        y1 = max(0, y1 - round(ABOVE * height))
    return frame[y1:y2, x1:x2]


def extract_missing_crops_from_video(
    entries: list[SubtitleEntry],
    video_path: str | Path,
    roi: ROIBox,
    max_width: int = 1920,
) -> int:
    """
    Fill missing `crop_jpeg` on entries by seeking once through `video_path` at each cue's midpoint.
    Enables AI Vision even when the user loaded an existing Video + imported .SRT!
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

        for entry in missing:
            mid_ms = (entry.start_ms + max(entry.start_ms, entry.end_ms)) // 2
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, mid_ms))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            jpg = encode_crop_jpeg(crop_of_cue(frame, roi, entry.text), max_width=max_width)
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


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _words(text: str) -> str:
    """Letters and accents only: two readings with equal words differ at most in marks and capitals."""
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFC", text).lower()).strip()


def _needs_a_second_look(entry: SubtitleEntry, verdict: Verdict) -> bool:
    """The AI reads other words than the scan in a line that reads well, or words too different to believe at once."""
    if verdict.refused:
        return bool(verdict.wanted)
    return (
        verdict.action == "edit"
        and read_clearly(entry.text, entry.confidence)
        and _words(verdict.text) != _words(entry.text)
    )


def proofread_subtitles_with_vision(
    entries: list[SubtitleEntry],
    config: AICleanerConfig,
    mode: str = "vision_all",  # "vision_all" | "text_only"
    video_path: str | Path | None = None,
    roi: ROIBox | None = None,
    vision_batch_size: int = 16,
    progress_cb: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> CleanReport:
    """
    AI cleaner:
      - `mode="text_only"`: delegates directly to `proofread_subtitles_with_ai`.
      - `mode="vision_all"`: sends the pictures of ALL cues to the Vision AI.
    What the AI wants to change in a line that reads well is asked again (`_confirm`).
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

    # 1. Fill missing crops from video if user opened Video + imported .SRT
    if video_path is not None and roi is not None:
        missing_targets = [e for e in entries if e.crop_jpeg is None]
        if missing_targets:
            if progress_cb:
                progress_cb(0, 1, f"Đang cắt {len(missing_targets)} ảnh màu gốc từ video...")
            extract_missing_crops_from_video(missing_targets, video_path, roi)

    vision_indices = [i for i, e in enumerate(entries) if e.crop_jpeg is not None]
    warnings: list[str] = []

    # Graceful fallback if no images are available at all (e.g. .SRT imported without opening video)
    if not vision_indices:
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

    # 2. Compute total progress steps
    v_batch = max(4, min(20, int(vision_batch_size)))
    total_vision_batches = (len(vision_indices) + v_batch - 1) // v_batch
    total_steps = total_vision_batches

    active_model = [config.model.strip() or (DEFAULT_GEMINI_MODELS[0] if config.provider == "gemini" else "qwen2.5vl:7b")]

    vision_verdicts: dict[int, Verdict] = {}
    fatal_config_error = False

    # 3. Run the Vision batches. Gemini: one worker per API key (each key keeps its own
    # inter-batch pacing), so 5 keys read ~5 batches at once. Other providers (often a local
    # Ollama) stay sequential.
    n_workers = 1
    if config.provider == "gemini":
        n_workers = max(1, min(len(config.api_keys), total_vision_batches))
    state_lock = threading.Lock()
    stop_flag = [False]  # set on cancel or fatal config error
    done_count = [0]

    def _ask(pictures: list[tuple[str, bytes]], system_prompt: str, user_prompt: str, key_cursor: list[int]) -> list[dict]:
        """The answer of the Vision AI to one request about `pictures` = (what is said about it, JPEG)."""
        if config.provider == "gemini":
            return _call_gemini_batch(
                batch_payload=[],
                config=config,
                key_cursor=key_cursor,
                active_model=active_model,
                notices=warnings,
                should_cancel=should_cancel,
                status_cb=(lambda msg: progress_cb(done_count[0] + 1, total_steps, msg)) if progress_cb else None,
                pictures=pictures,
                system_prompt=system_prompt,
                user_prompt_override=user_prompt,
            )
        notes = [label for label, _ in pictures if not label[1:].isdigit()]
        return _call_openai_compat_batch(
            batch_payload=[],
            config=config,
            key_cursor=key_cursor,
            image_jpeg=build_contact_sheet_jpeg([(k, jpeg) for k, (_, jpeg) in enumerate(pictures, start=1)]),
            system_prompt=system_prompt,
            user_prompt_override="\n".join([user_prompt, *notes]),
            should_cancel=should_cancel,
        )

    def _pause() -> bool:
        """Wait as long as one API key has to rest between two requests. True = cancelled."""
        if config.provider == "gemini" and config.inter_batch_delay_sec > 0:
            if _cancellable_sleep(float(config.inter_batch_delay_sec), should_cancel):
                stop_flag[0] = True
        return stop_flag[0]

    def _read(rows: list[int], key_cursor: list[int]) -> str:
        """Ask about the pictures of `rows` and keep the usable answers. Returns what went wrong ("" = nothing)."""
        pictures = [(f"#{k}", entries[i].crop_jpeg or b"") for k, i in enumerate(rows, start=1)]
        user_prompt = (
            f"Ngôn ngữ phụ đề chính: {config.language_hint}.\n"
            f"Hãy đọc chính xác {len(rows)} dải phụ đề đánh số từ #1 đến #{len(rows)} trong ảnh đính kèm "
            f"và trả về đúng {len(rows)} phần tử JSON theo id từ 1 đến {len(rows)}."
        )
        try:
            ai_items = _ask(pictures, build_vision_system_prompt(config), user_prompt, key_cursor)
        except ValueError as exc:  # no list of answers
            return f"AI trả lời hỏng ({exc})"
        verdicts, warning = judge_ai_answers([entries[i] for i in rows], ai_items, has_image=True)
        with state_lock:
            vision_verdicts.update((i, v) for i, v in zip(rows, verdicts) if v is not None)
        return warning or ("AI bỏ sót câu" if None in verdicts else "")

    def _run_sheet(vb_idx: int, key_cursor: list[int]) -> None:
        nonlocal fatal_config_error
        chunk_indices = vision_indices[vb_idx * v_batch : (vb_idx + 1) * v_batch]
        if progress_cb:
            progress_cb(
                done_count[0] + 1,
                total_steps,
                f"👁 AI Vision đang đọc ảnh, lượt {vb_idx + 1}/{total_vision_batches} ({len(chunk_indices)} câu — {active_model[0]})...",
            )

        try:
            problem = _read(chunk_indices, key_cursor)
            if problem and not _pause():  # an AI rarely slips twice in the same place
                left = [i for i in chunk_indices if i not in vision_verdicts]
                problem = _read(left, key_cursor)
            left = [i for i in chunk_indices if i not in vision_verdicts]
            if left:
                warnings.append(
                    f"Lượt đọc ảnh {vb_idx + 1}/{total_vision_batches}: {problem}, giữ nguyên chữ quét của {len(left)} câu."
                )

        except FatalAIConfigError as exc:
            with state_lock:
                if not fatal_config_error:
                    warnings.append(str(exc))
                fatal_config_error = True
                stop_flag[0] = True
        except Exception as exc:
            warnings.append(f"Lượt đọc ảnh {vb_idx + 1}/{total_vision_batches} giữ nguyên bản gốc do lỗi: {exc}")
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
            if n > 0 and _pause():
                return
            _run_sheet(vb_idx, key_cursor)

    if total_vision_batches:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for fut in [pool.submit(_worker, w) for w in range(n_workers)]:
                fut.result()
        if stop_flag[0] and not fatal_config_error:
            warnings.append("Đã dừng AI Vision giữa chừng theo yêu cầu.")

    # 4. A second look at what the AI wants to change in lines that read well: it misreads accents too
    doubts: dict[int, str] = {}
    asked = [] if fatal_config_error else [i for i, v in vision_verdicts.items() if _needs_a_second_look(entries[i], v)]

    def _confirm(rows: list[int], key_cursor: list[int]) -> None:
        """Both spellings and the picture: only what the AI chooses now as well is taken."""
        choices = [(entries[i].text, vision_verdicts[i].wanted or vision_verdicts[i].text) for i in rows]
        chosen: dict[int, tuple[str, bool]] = {}
        try:
            if not stop_flag[0] and not (should_cancel and should_cancel()):
                pictures = []
                for k, (i, pair) in enumerate(zip(rows, choices), start=1):
                    one, two = pair if k % 2 else pair[::-1]  # no side is always the first
                    pictures.append((f"#{k}: “{_one_line(one)}” hay “{_one_line(two)}”?", entries[i].crop_jpeg or b""))
                system = _with_layout(_SECOND_LOOK_PROMPT, config)
                prompt = f"Có {len(rows)} dải, đánh số từ #1 đến #{len(rows)}. Mỗi dải chọn đúng một trong hai cách đọc."
                chosen, _ = parse_answers(len(rows), _ask(pictures, system, prompt, key_cursor))
        except Exception as exc:
            warnings.append(f"Không nhìn lại được {len(rows)} câu AI muốn đổi, đã giữ chữ quét: {exc}")
        for k, (i, (scanned, answered)) in enumerate(zip(rows, choices), start=1):
            final = _words(chosen.get(k, ("", False))[0])
            if final == _words(answered):
                vision_verdicts[i] = Verdict("edit", answered)
                continue
            if vision_verdicts[i].refused:
                continue
            kept = take_dots(scanned, answered)
            vision_verdicts[i] = Verdict("keep" if kept == scanned else "edit", kept)
            if final != _words(scanned):
                doubts[i] = f"{DOUBT}: AI đọc là “{_one_line(answered)}” nhưng nhìn lại thì không chắc, đã giữ"

    if asked:
        if progress_cb:
            progress_cb(total_vision_batches, total_steps, f"👁 AI Vision đang nhìn lại {len(asked)} câu muốn đổi...")
        for n, first in enumerate(range(0, len(asked), v_batch)):
            _confirm(asked[first : first + v_batch], [n])

    outcomes: dict[int, tuple[Verdict | None, str, float | None]] = {}
    reasons = {"edit": "👁 AI Vision đọc ảnh gốc", "drop": "👁 AI Vision xóa rác/trống", "keep": "Giữ nguyên"}
    for i, verdict in vision_verdicts.items():
        # Now read from the picture by a second reader
        read_twice = max(0.99, entries[i].confidence)
        outcomes[i] = (verdict, doubts[i], None) if i in doubts else (verdict, reasons[verdict.action], read_twice)

    return build_ai_report(entries, outcomes, warnings, active_model[0])

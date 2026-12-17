"""
Optional AI subtitle proofreader (Google Gemini API & Ollama / OpenAI-compatible REST).

Uses pure `requests` (zero extra SDKs), preserves 100% of cue timestamps via strict ID mapping,
supports automatic multi-key rotation on HTTP 429 rate limits, and stores user settings
strictly outside the Git repository under %APPDATA%\\VideoSubFinderModern\\settings.json.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Callable
import requests

from vsf_core.cleaner import CleanChange, CleanReport
from vsf_core.models import SubtitleEntry

DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
)

GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta"

_SYSTEM_PROMPT = """Bạn là chuyên gia biên tập và hiệu đính phụ đề phim (Hardsub OCR).
Nhiệm vụ của bạn là sửa lỗi nhận diện chữ (OCR) cho danh sách câu phụ đề đầu vào ở dạng JSON:
[{"id": 1, "text": "..."}, ...]

Quy tắc bắt buộc:
1. Chỉ sửa lỗi OCR: lỗi sai dấu thanh tiếng Việt (ví dụ "Khống hổ" -> "Không hổ", "Chầm Vương" -> "Châm Vương"), lỗi dính từ ("ôngmộtcở hội rattầy" -> "ông một cơ hội ra tay"), lỗi nhầm ký tự ("VậM" -> "Vậy", "cô ấg" -> "cô ấy"), ký tự rác thừa.
2. GIỮ NGUYÊN ý nghĩa, văn phong nhân vật và giữ nguyên ngôn ngữ gốc (không dịch sang ngôn ngữ khác).
3. Nếu một dòng hoàn toàn là rác OCR vô nghĩa không thể hiểu hoặc là dòng credit/watermark web phim, đặt "drop": true và "text": "".
4. KHÔNG được thêm, bớt hay đổi số "id". Trả về ĐÚNG số lượng phần tử và đúng từng "id".
5. Chỉ trả về duy nhất một mảng JSON hợp lệ có cấu trúc:
[{"id": 1, "text": "câu đã sửa sạch", "drop": false}]"""


@dataclass(slots=True)
class AICleanerConfig:
    """Configuration for AI subtitle proofreading."""

    provider: str = "gemini"  # "gemini" | "openai_compatible"
    api_keys: list[str] = field(default_factory=list)
    model: str = "gemini-2.5-flash"
    base_url: str = "http://localhost:11434/v1"
    batch_size: int = 35
    language_hint: str = "Tiếng Việt"
    timeout_sec: int = 90


def parse_api_keys(raw_text: str) -> list[str]:
    """Parse one or multiple API keys separated by newlines or commas, deduplicating in order."""
    seen: set[str] = set()
    keys: list[str] = []
    for part in re.split(r"[\r\n,;]+", raw_text or ""):
        k = part.strip()
        if k and k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


def get_user_settings_path() -> Path:
    """Return user-private config path outside any project Git workspace."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return base / "VideoSubFinderModern" / "settings.json"


def load_cleaner_settings(settings_path: Path | None = None) -> dict[str, Any]:
    """Load saved cleaner & AI preferences safely (returns empty dict if missing/corrupt)."""
    path = settings_path or get_user_settings_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_cleaner_settings(data: dict[str, Any], settings_path: Path | None = None) -> Path:
    """Persist cleaner preferences to user-private AppData folder outside the repo."""
    path = settings_path or get_user_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    """Parse JSON array from LLM output, stripping optional ```json markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try extracting first [...] JSON array substring if prose surrounded it
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if isinstance(parsed, dict):
        # Some OpenAI-compatible endpoints wrap the list inside {"items": [...]} or {"subtitles": [...]}
        for val in parsed.values():
            if isinstance(val, list):
                parsed = val
                break

    if not isinstance(parsed, list):
        raise ValueError("AI không trả về mảng JSON hợp lệ.")
    return [item for item in parsed if isinstance(item, dict)]


def list_available_models(config: AICleanerConfig) -> list[str]:
    """Fetch available model IDs from Gemini API or Ollama/OpenAI-compatible endpoint."""
    if config.provider == "gemini":
        if not config.api_keys:
            raise ValueError("Vui lòng nhập ít nhất 1 Gemini API Key để tải danh sách model.")
        last_err = ""
        for key in config.api_keys:
            resp = requests.get(
                f"{GEMINI_API_ROOT}/models",
                params={"key": key, "pageSize": 100},
                timeout=20,
            )
            if resp.status_code == 200:
                models: list[str] = []
                for m in resp.json().get("models", []):
                    methods = m.get("supportedGenerationMethods", [])
                    if "generateContent" not in methods:
                        continue
                    name = str(m.get("name", ""))
                    if name.startswith("models/"):
                        name = name[len("models/") :]
                    if "gemini" in name.lower():
                        models.append(name)

                def _rank(mname: str) -> tuple[int, str]:
                    low = mname.lower()
                    if "2.5-pro" in low:
                        return (0, low)
                    if "2.5-flash" in low and "lite" not in low:
                        return (1, low)
                    if "pro" in low:
                        return (2, low)
                    if "flash" in low:
                        return (3, low)
                    return (4, low)

                models.sort(key=_rank)
                return models
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
        raise RuntimeError(f"Không thể tải danh sách model Gemini ({last_err})")

    # OpenAI-compatible / Ollama
    base = config.base_url.rstrip("/")
    headers: dict[str, str] = {}
    if config.api_keys:
        headers["Authorization"] = f"Bearer {config.api_keys[0]}"
    resp = requests.get(f"{base}/models", headers=headers, timeout=15)
    if resp.status_code != 200:
        raise RuntimeError(f"Không thể kết nối {base}/models (HTTP {resp.status_code})")
    data = resp.json()
    items = data.get("data", []) if isinstance(data, dict) else []
    return sorted(str(m.get("id", "")) for m in items if m.get("id"))


def _call_gemini_batch(
    batch_payload: list[dict[str, Any]],
    config: AICleanerConfig,
    key_cursor: list[int],
) -> list[dict[str, Any]]:
    """Send one batch to Gemini generateContent API, rotating across api_keys on HTTP 429."""
    if not config.api_keys:
        raise ValueError("Chưa nhập Gemini API Key.")

    user_prompt = (
        f"Ngôn ngữ phụ đề: {config.language_hint}.\n"
        f"Hãy hiệu đính danh sách phụ đề sau và trả về mảng JSON:\n"
        f"{json.dumps(batch_payload, ensure_ascii=False)}"
    )
    body = {
        "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    model_id = config.model.strip() or "gemini-2.5-flash"
    url = f"{GEMINI_API_ROOT}/models/{model_id}:generateContent"

    n_keys = len(config.api_keys)
    start_idx = key_cursor[0]
    last_error = ""

    for attempt in range(n_keys):
        idx = (start_idx + attempt) % n_keys
        api_key = config.api_keys[idx]
        resp = requests.post(url, params={"key": api_key}, json=body, timeout=config.timeout_sec)

        if resp.status_code == 200:
            key_cursor[0] = idx
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError("Gemini trả về rỗng (không có candidates).")
            parts = candidates[0].get("content", {}).get("parts", [])
            text_out = "".join(str(p.get("text", "")) for p in parts)
            return _extract_json_array(text_out)

        last_error = f"HTTP {resp.status_code}: {resp.text[:240]}"
        if resp.status_code in (429, 403, 503):
            key_cursor[0] = (idx + 1) % n_keys
            continue
        raise RuntimeError(f"Gemini API lỗi ({last_error})")

    raise RuntimeError(f"Tất cả {n_keys} API Key đều chạm giới hạn hoặc lỗi ({last_error})")


def _call_openai_compat_batch(
    batch_payload: list[dict[str, Any]],
    config: AICleanerConfig,
    key_cursor: list[int],
) -> list[dict[str, Any]]:
    """Send one batch to Ollama Local or any OpenAI-compatible chat completions endpoint."""
    base = config.base_url.rstrip("/")
    url = f"{base}/chat/completions"
    user_prompt = (
        f"Ngôn ngữ phụ đề: {config.language_hint}.\n"
        f"Hãy hiệu đính danh sách phụ đề sau và chỉ trả về mảng JSON:\n"
        f"{json.dumps(batch_payload, ensure_ascii=False)}"
    )
    body = {
        "model": config.model.strip() or "qwen2.5:7b",
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    keys_to_try = config.api_keys if config.api_keys else [""]
    n_keys = len(keys_to_try)
    start_idx = key_cursor[0]
    last_error = ""

    for attempt in range(n_keys):
        idx = (start_idx + attempt) % n_keys
        api_key = keys_to_try[idx]
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        resp = requests.post(url, headers=headers, json=body, timeout=config.timeout_sec)
        if resp.status_code == 200:
            key_cursor[0] = idx
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("API không trả về choices.")
            content = str(choices[0].get("message", {}).get("content", ""))
            return _extract_json_array(content)

        last_error = f"HTTP {resp.status_code}: {resp.text[:240]}"
        if resp.status_code in (429, 403, 503):
            key_cursor[0] = (idx + 1) % n_keys
            continue
        raise RuntimeError(f"OpenAI/Ollama API lỗi ({last_error})")

    raise RuntimeError(f"API lỗi sau khi thử hết key ({last_error})")


def proofread_subtitles_with_ai(
    entries: list[SubtitleEntry],
    config: AICleanerConfig,
    progress_cb: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> CleanReport:
    """
    Proofread subtitles in batches via Gemini or Ollama/OpenAI-compatible REST API.

    Strictly preserves original start_ms/end_ms per entry ID. On any batch failure,
    preserves original entries for that batch and appends a descriptive warning.
    """
    if not entries:
        return CleanReport(entries=[], changes=[])

    batch_size = max(5, min(80, int(config.batch_size)))
    total_batches = (len(entries) + batch_size - 1) // batch_size

    out_entries: list[SubtitleEntry] = []
    changes: list[CleanChange] = []
    warnings: list[str] = []
    removed_count = 0
    edited_count = 0
    key_cursor = [0]

    for b_idx in range(total_batches):
        if should_cancel and should_cancel():
            warnings.append("Đã dừng AI chuẩn hóa giữa chừng theo yêu cầu.")
            # Preserve remaining unprocessed entries untouched
            for rem in entries[b_idx * batch_size :]:
                out_entries.append(
                    SubtitleEntry(len(out_entries) + 1, rem.start_ms, rem.end_ms, rem.text, rem.confidence)
                )
                changes.append(CleanChange("keep", rem.start_ms, rem.end_ms, rem.text, rem.text, "Chưa xử lý (đã dừng)"))
            break

        batch = entries[b_idx * batch_size : (b_idx + 1) * batch_size]
        if progress_cb:
            progress_cb(b_idx + 1, total_batches, f"Đang xử lý lô {b_idx + 1}/{total_batches} ({len(batch)} dòng)...")

        payload = [{"id": i + 1, "text": item.text} for i, item in enumerate(batch)]

        try:
            if config.provider == "gemini":
                ai_items = _call_gemini_batch(payload, config, key_cursor)
            else:
                ai_items = _call_openai_compat_batch(payload, config, key_cursor)

            by_id: dict[int, dict[str, Any]] = {}
            for obj in ai_items:
                try:
                    item_id = int(obj["id"])
                    by_id[item_id] = obj
                except (KeyError, TypeError, ValueError):
                    continue

            for local_idx, orig in enumerate(batch, start=1):
                ai_obj = by_id.get(local_idx)
                if ai_obj is None:
                    # Missing ID from AI output -> safely keep original
                    out_entries.append(
                        SubtitleEntry(len(out_entries) + 1, orig.start_ms, orig.end_ms, orig.text, orig.confidence)
                    )
                    changes.append(CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, orig.text, "Giữ nguyên"))
                    continue

                drop_flag = bool(ai_obj.get("drop", False))
                new_text = str(ai_obj.get("text", "")).strip()
                if drop_flag or not new_text:
                    removed_count += 1
                    changes.append(
                        CleanChange("removed", orig.start_ms, orig.end_ms, orig.text, "", "AI loại bỏ dòng rác")
                    )
                    continue

                out_entries.append(
                    SubtitleEntry(len(out_entries) + 1, orig.start_ms, orig.end_ms, new_text, orig.confidence)
                )
                if new_text != orig.text:
                    edited_count += 1
                    changes.append(
                        CleanChange("edited", orig.start_ms, orig.end_ms, orig.text, new_text, "AI sửa chính tả")
                    )
                else:
                    changes.append(
                        CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, new_text, "Giữ nguyên")
                    )
        except Exception as exc:
            warnings.append(f"Lô {b_idx + 1}/{total_batches} giữ nguyên bản gốc do lỗi: {exc}")
            for orig in batch:
                out_entries.append(
                    SubtitleEntry(len(out_entries) + 1, orig.start_ms, orig.end_ms, orig.text, orig.confidence)
                )
                changes.append(
                    CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, orig.text, "Giữ nguyên (lỗi API)")
                )

    return CleanReport(
        entries=out_entries,
        changes=changes,
        removed_count=removed_count,
        merged_count=0,
        edited_count=edited_count,
        kept_count=len(out_entries),
        warnings=warnings,
    )

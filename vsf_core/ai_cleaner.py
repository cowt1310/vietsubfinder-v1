"""
Optional AI subtitle proofreader (Google Gemini API & Ollama / OpenAI-compatible REST).

Uses pure `requests` (zero extra SDKs), preserves 100% of cue timestamps via strict ID mapping,
supports automatic multi-key rotation on HTTP 429 rate limits, and stores user settings
strictly outside the Git repository under %APPDATA%\\VideoSubFinderModern\\settings.json.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from difflib import SequenceMatcher
import time
from typing import Any, Callable
import requests

from vsf_core.cleaner import CleanChange, CleanReport, strip_vietnamese_accents, vietnamese_cleanliness_score
from vsf_core.models import SubtitleEntry

DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-4-carbon",
    "gemini-2.5-pro",
)

GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
_NON_TEXT_MODEL_TOKENS = ("tts", "image", "audio", "embedding", "robotics", "computer-use", "aqa", "imagen", "veo")


class FatalAIConfigError(RuntimeError):
    """Non-retryable configuration error (e.g. retired/missing model 404 or invalid API key 400/401)."""

AI_STYLE_PROFILES: dict[str, tuple[str, str]] = {
    "general": (
        "Phổ thông (Mọi thể loại)",
        "",
    ),
    "historical": (
        "Cổ trang / Tiên hiệp / Kiếm hiệp",
        (
            "Hồ sơ bổ sung (Cổ trang / Tiên hiệp): kiểm tra nhất quán đại từ ngôi thứ hai khi bối cảnh "
            'dùng xưng hô cổ trang ("ta", "huynh", "muội", "sư phụ", "đại nhân", "tiền bối"...): '
            'nếu nhân vật gọi trực tiếp đối phương thì sửa lỗi OCR "người" -> "ngươi"; '
            'KHÔNG đổi danh từ chỉ con người nói chung ("một người", "người đời", "không một bóng người").'
        ),
    ),
}

_BASE_SYSTEM_PROMPT = """Bạn là chuyên gia biên tập và hiệu đính phụ đề phim (Hardsub OCR).
Nhiệm vụ của bạn là sửa lỗi nhận diện chữ (OCR) cho danh sách câu phụ đề đầu vào ở dạng JSON:
[{"id": 1, "text": "..."}, ...]

Quy tắc bắt buộc:
1. Chỉ sửa lỗi OCR: lỗi sai dấu thanh, lỗi nuốt/nhầm ký tự cuối, lỗi dính từ thiếu khoảng trắng, ký tự rác thừa. Ưu tiên sửa sát mặt chữ OCR nhất, KHÔNG tự bịa từ mới làm lệch nghĩa gốc.
2. GIỮ NGUYÊN ý nghĩa, văn phong nhân vật, ngôn ngữ gốc (không dịch sang ngôn ngữ khác) và giữ dấu ba chấm "..." ở cuối các câu nói ngập ngừng/bỏ lửng.
3. Nếu một dòng hoàn toàn là rác OCR vô nghĩa (kể cả ký tự đơn lẻ rời rạc do nhiễu nền không ăn nhập ngữ cảnh) hoặc là dòng credit/watermark web phim, đặt "drop": true và "text": "".
4. KHÔNG được thêm, bớt hay đổi số "id". Trả về ĐÚNG số lượng phần tử và đúng từng "id".
5. Chỉ trả về duy nhất một mảng JSON hợp lệ có cấu trúc:
[{"id": 1, "text": "câu đã sửa sạch", "drop": false}]"""

# Backward-compatible alias for generic default system prompt
_SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT


@dataclass(slots=True)
class AICleanerConfig:
    """Configuration for AI subtitle proofreading."""

    provider: str = "gemini"  # "gemini" | "openai_compatible"
    api_keys: list[str] = field(default_factory=list)
    model: str = "gemini-3.5-flash-lite"
    base_url: str = "http://localhost:11434/v1"
    batch_size: int = 60
    language_hint: str = "Tiếng Việt"
    style_profile: str = "general"  # "general" | "historical"
    custom_instructions: str = ""
    timeout_sec: int = 90
    max_transient_retries: int = 4
    retry_delay_sec: float = 2.0
    inter_batch_delay_sec: float = 0.8


_AI_NORM_RE = re.compile(r"[\W_]+", flags=re.UNICODE)
# Generic credit/watermark hints (no site names): "vietsub", "subteam", or a domain such as "xyz.me"
_WATERMARK_HINT_RE = re.compile(r"(?i)vietsub|subteam|\b[a-z0-9-]+\.(?:me|com|net|org|tv|vn|cc|xyz|top|info)\b")


def ai_change_is_safe(orig_text: str, new_text: str, drop: bool, has_image: bool = False) -> bool:
    """
    Recall guard for AI answers: a line the OCR read cleanly may not be deleted, nor swapped for an
    unrelated sentence (an AI that shifts ids puts a neighbour's text on the wrong timestamp).
    Garbage OCR, credit/watermark lines and, when the AI saw the picture, tiny 1-3 letter cues stay free to fix.
    """
    orig_norm = strip_vietnamese_accents(_AI_NORM_RE.sub("", orig_text.lower()))
    if not orig_norm or vietnamese_cleanliness_score(orig_text) < 0.65:
        return True
    if _WATERMARK_HINT_RE.search(orig_text):
        return True
    if has_image and len(orig_norm) < 4:
        return True
    if drop or not new_text.strip():
        return False
    return _only_spelling_fixes(orig_text, new_text)


def _ai_words(text: str) -> list[str]:
    return [w for w in (strip_vietnamese_accents(_AI_NORM_RE.sub("", tok.lower())) for tok in text.split()) if w]


def _only_spelling_fixes(orig_text: str, new_text: str) -> bool:
    """
    True when `new_text` keeps the meaning of a clean OCR line: casing, accents and punctuation may change,
    a misread word may be corrected to a look-alike ("gười"->"người", "nhuynh"->"là huynh"), at most one
    short word may be added, but no real word may vanish or turn into a different one ("cô"->"bất cứ").
    """
    old_w, new_w = _ai_words(orig_text), _ai_words(new_text)
    inserted = 0
    for op, i1, i2, j1, j2 in SequenceMatcher(None, old_w, new_w, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        old_chunk, new_chunk = "".join(old_w[i1:i2]), "".join(new_w[j1:j2])
        if op == "insert":
            inserted += j2 - j1
            if inserted > 1:
                return False
        elif op == "delete":
            if len(old_chunk) > 1:  # a whole word removed
                return False
        elif SequenceMatcher(None, old_chunk, new_chunk).ratio() < 0.75:
            one_letter_misread = len(old_chunk) == len(new_chunk) and sum(x != y for x, y in zip(old_chunk, new_chunk)) == 1
            if not one_letter_misread:  # "đà"->"là" is OCR, "cô"->"bất cứ" is rewording
                return False
    return True


def build_ai_system_prompt(config: AICleanerConfig) -> str:
    """Compose the text-proofreading system prompt from generic core rules + optional profile/custom notes."""
    parts = [_BASE_SYSTEM_PROMPT]
    profile_rule = AI_STYLE_PROFILES.get(config.style_profile, ("", ""))[1].strip()
    if profile_rule:
        parts.append(profile_rule)
    custom = config.custom_instructions.strip()
    if custom:
        parts.append(f"Ghi chú riêng cho phim hiện tại:\n{custom}")
    return "\n\n".join(parts)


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


def _extract_http_error_message(resp: requests.Response) -> str:
    """Extract clean human-readable message from Gemini / OpenAI JSON error payloads."""
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"]).strip()
            if isinstance(err, str) and err.strip():
                return err.strip()
            if data.get("message"):
                return str(data["message"]).strip()
    except Exception:
        pass
    return (resp.text or "").strip()[:320]


def _model_sort_key(model_name: str) -> tuple[int, int, int, int, str]:
    """Sort Gemini text models preferring Free-tier friendly Flash/Flash-Lite newest-first."""
    low = model_name.lower()
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", low)
    major = int(m.group(1)) if m else 0
    minor = int(m.group(2)) if (m and m.group(2)) else 0
    # Demote retired/preview/experimental variants
    is_dep = 1 if any(tag in low for tag in ("argon", "exp", "preview", "thinking")) else 0
    # Prefer Free-tier-friendly Flash-Lite / Flash before Paid-only Pro / Carbon / Neon
    if "flash-lite" in low or "lite" in low:
        tier = 0
    elif "flash" in low:
        tier = 1
    elif "carbon" in low or "pro" in low:
        tier = 2
    else:
        tier = 3
    return (is_dep, tier, -major, -minor, low)


def list_available_models(config: AICleanerConfig) -> list[str]:
    """Fetch available model IDs from Gemini API or Ollama/OpenAI-compatible endpoint."""
    if config.provider == "gemini":
        if not config.api_keys:
            raise ValueError("Vui lòng nhập ít nhất 1 Gemini API Key để tải danh sách model.")
        last_err = ""
        for key in config.api_keys:
            resp = requests.get(
                f"{GEMINI_API_ROOT}/models",
                params={"pageSize": 100},
                headers=_gemini_headers(key),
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
                    low = name.lower()
                    if "gemini" in low and not any(tok in low for tok in _NON_TEXT_MODEL_TOKENS):
                        models.append(name)

                models.sort(key=_model_sort_key)
                return models
            last_err = f"HTTP {resp.status_code}: {_extract_http_error_message(resp)}"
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


def _gemini_headers(api_key: str) -> dict[str, str]:
    """Send the Gemini key in a header (never in the URL query, which leaks into error messages/logs)."""
    return {"x-goog-api-key": api_key}


def _redact_keys(message: str, keys: list[str]) -> str:
    """Mask any API key that might appear inside an error string before it reaches the UI."""
    out = message
    for k in keys:
        if k and len(k) >= 6:
            out = out.replace(k, k[:4] + "…")
    return out


def _describe_network_error(exc: requests.RequestException, keys: list[str]) -> str:
    kind = "Hết thời gian chờ" if isinstance(exc, requests.Timeout) else "Lỗi kết nối mạng"
    return _redact_keys(f"{kind} ({type(exc).__name__})", keys)


_TRANSIENT_NET_ERRORS = (requests.Timeout, requests.ConnectionError)


def _cancellable_sleep(seconds: float, should_cancel: Callable[[], bool] | None) -> bool:
    """Sleep in small slices so UI Stop button cancels immediately. Returns True if cancelled."""
    if seconds <= 0:
        return bool(should_cancel and should_cancel())
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if should_cancel and should_cancel():
            return True
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
    return bool(should_cancel and should_cancel())


def _call_gemini_batch(
    batch_payload: list[dict[str, Any]],
    config: AICleanerConfig,
    key_cursor: list[int],
    active_model: list[str] | None = None,
    notices: list[str] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    status_cb: Callable[[str], None] | None = None,
    image_jpeg: bytes | None = None,
    system_prompt: str | None = None,
    user_prompt_override: str | None = None,
) -> list[dict[str, Any]]:
    """
    Send one text or vision batch to Gemini generateContent API.

    - Automatically rotates across `api_keys` on HTTP 429 / 403 / 503.
    - Retries transient HTTP 503/500/502/504 high-demand spikes with cancellable backoff.
    - If Google returns HTTP 404 recommending a replacement model
      (e.g. "Please update your code to use models/gemini-4-carbon"),
      automatically retries with the recommended model (up to 2 hops).
    """
    if not config.api_keys:
        raise ValueError("Chưa nhập Gemini API Key.")

    user_prompt = user_prompt_override or (
        f"Ngôn ngữ phụ đề: {config.language_hint}.\n"
        f"Hãy hiệu đính danh sách phụ đề sau và trả về mảng JSON:\n"
        f"{json.dumps(batch_payload, ensure_ascii=False)}"
    )
    user_parts: list[dict[str, Any]] = [{"text": user_prompt}]
    if image_jpeg is not None:
        user_parts.append(
            {
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(image_jpeg).decode("ascii"),
                }
            }
        )
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt or build_ai_system_prompt(config)}]},
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    model_ref = active_model if active_model is not None else [config.model.strip() or DEFAULT_GEMINI_MODELS[0]]
    tried_models: set[str] = set()
    max_rounds = max(1, 1 + int(config.max_transient_retries))

    for _hop in range(3):
        model_id = model_ref[0] or DEFAULT_GEMINI_MODELS[0]
        tried_models.add(model_id)
        url = f"{GEMINI_API_ROOT}/models/{model_id}:generateContent"

        n_keys = len(config.api_keys)
        last_error = ""
        switched_model = False

        for round_idx in range(max_rounds):
            start_idx = key_cursor[0]
            saw_transient = False

            for attempt in range(n_keys):
                if should_cancel and should_cancel():
                    raise RuntimeError("Đã hủy theo yêu cầu.")
                idx = (start_idx + attempt) % n_keys
                api_key = config.api_keys[idx]
                try:
                    resp = requests.post(
                        url, headers=_gemini_headers(api_key), json=body, timeout=config.timeout_sec
                    )
                except _TRANSIENT_NET_ERRORS as exc:
                    # Timeout / dropped connection: rotate to the next key and retry with backoff
                    last_error = _describe_network_error(exc, config.api_keys)
                    key_cursor[0] = (idx + 1) % n_keys
                    saw_transient = True
                    continue

                if resp.status_code == 200:
                    key_cursor[0] = idx
                    data = resp.json()
                    candidates = data.get("candidates") or []
                    if not candidates:
                        raise RuntimeError("Gemini trả về rỗng (không có candidates).")
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text_out = "".join(str(p.get("text", "")) for p in parts)
                    return _extract_json_array(text_out)

                err_msg = _extract_http_error_message(resp)
                last_error = f"HTTP {resp.status_code}: {err_msg}"
                if resp.status_code in (429, 403, 500, 502, 503, 504):
                    key_cursor[0] = (idx + 1) % n_keys
                    if resp.status_code in (500, 502, 503, 504) or (
                        resp.status_code == 429 and "limit: 0" not in err_msg.lower()
                    ):
                        saw_transient = True
                    continue
                if resp.status_code == 404:
                    sug_match = re.search(
                        r"use\s+models/([a-zA-Z0-9._-]+)",
                        err_msg.replace(f"models/{model_id}", ""),
                        flags=re.IGNORECASE,
                    )
                    if sug_match:
                        replacement = sug_match.group(1).strip()
                        if replacement and replacement not in tried_models:
                            if notices is not None:
                                notices.append(
                                    f"ℹ️ Google ngừng '{model_id}' cho tài khoản mới — đã tự động chuyển sang '{replacement}'."
                                )
                            model_ref[0] = replacement
                            switched_model = True
                            break
                    raise FatalAIConfigError(
                        f"Model '{model_id}' không còn được Google hỗ trợ hoặc không tồn tại. "
                        f"Hãy bấm nút '🔄 Tải model' để chọn model mới nhất.\nChi tiết: {err_msg}"
                    )
                if resp.status_code in (400, 401):
                    raise FatalAIConfigError(f"API Key hoặc cấu hình không hợp lệ ({last_error})")
                raise RuntimeError(f"Gemini API lỗi ({last_error})")

            if switched_model:
                break
            if "free_tier" in last_error.lower() and "limit: 0" in last_error.lower():
                raise FatalAIConfigError(
                    f"Model '{model_id}' có hạn mức Free Tier = 0 (Google chỉ mở model này cho tài khoản có gắn thẻ Billing). "
                    f"Hãy bấm mũi tên '⌄' đổi sang model hỗ trợ miễn phí như 'gemini-3.5-flash-lite' hoặc 'gemini-2.5-flash-lite'."
                )
            if saw_transient and round_idx + 1 < max_rounds:
                wait_sec = float(config.retry_delay_sec) * (round_idx + 1)
                if status_cb:
                    status_cb(
                        f"Server Google đang bận hoặc mất kết nối — tự thử lại lần {round_idx + 2}/{max_rounds} sau {wait_sec:.0f}s..."
                    )
                if _cancellable_sleep(wait_sec, should_cancel):
                    raise RuntimeError("Đã hủy theo yêu cầu.")
                continue
            if saw_transient and "503" in last_error:
                # Try one alternate Free-tier Flash-Lite model before giving up on a prolonged 503 spike
                fallback_candidates = [
                    m for m in ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite") if m not in tried_models
                ]
                if fallback_candidates:
                    fb = fallback_candidates[0]
                    if status_cb:
                        status_cb(f"Model '{model_id}' vẫn quá tải 503 — tự chuyển dự phòng sang '{fb}'...")
                    if notices is not None:
                        notices.append(
                            f"ℹ️ '{model_id}' quá tải tạm thời (503) — đã tự chuyển lô này sang '{fb}'."
                        )
                    model_ref[0] = fb
                    switched_model = True
                    break
            raise RuntimeError(f"Tất cả {n_keys} API Key đều chạm giới hạn hoặc lỗi ({last_error})")

        if switched_model:
            continue

    raise FatalAIConfigError(f"Không tìm thấy model Gemini khả dụng sau khi tự chuyển ({', '.join(sorted(tried_models))}).")


def _call_openai_compat_batch(
    batch_payload: list[dict[str, Any]],
    config: AICleanerConfig,
    key_cursor: list[int],
    image_jpeg: bytes | None = None,
    system_prompt: str | None = None,
    user_prompt_override: str | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Send one text or vision batch to Ollama Local or any OpenAI-compatible chat completions endpoint."""
    base = config.base_url.rstrip("/")
    url = f"{base}/chat/completions"
    user_prompt = user_prompt_override or (
        f"Ngôn ngữ phụ đề: {config.language_hint}.\n"
        f"Hãy hiệu đính danh sách phụ đề sau và chỉ trả về mảng JSON:\n"
        f"{json.dumps(batch_payload, ensure_ascii=False)}"
    )
    user_content: Any
    if image_jpeg is not None:
        b64_img = base64.b64encode(image_jpeg).decode("ascii")
        user_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
        ]
    else:
        user_content = user_prompt

    body = {
        "model": config.model.strip() or "qwen2.5:7b",
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt or build_ai_system_prompt(config)},
            {"role": "user", "content": user_content},
        ],
    }

    keys_to_try = config.api_keys if config.api_keys else [""]
    n_keys = len(keys_to_try)
    last_error = ""
    max_rounds = max(1, 1 + int(config.max_transient_retries))

    for round_idx in range(max_rounds):
        start_idx = key_cursor[0]
        saw_network_error = False

        for attempt in range(n_keys):
            if should_cancel and should_cancel():
                raise RuntimeError("Đã hủy theo yêu cầu.")
            idx = (start_idx + attempt) % n_keys
            api_key = keys_to_try[idx]
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            try:
                resp = requests.post(url, headers=headers, json=body, timeout=config.timeout_sec)
            except _TRANSIENT_NET_ERRORS as exc:
                # Timeout / dropped connection (e.g. Ollama still loading a model): rotate, then retry with backoff
                last_error = _describe_network_error(exc, config.api_keys)
                key_cursor[0] = (idx + 1) % n_keys
                saw_network_error = True
                continue
            if resp.status_code == 200:
                key_cursor[0] = idx
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError("API không trả về choices.")
                content = str(choices[0].get("message", {}).get("content", ""))
                return _extract_json_array(content)

            last_error = f"HTTP {resp.status_code}: {_redact_keys(resp.text[:240], config.api_keys)}"
            if resp.status_code in (429, 403, 503):
                key_cursor[0] = (idx + 1) % n_keys
                continue
            raise RuntimeError(f"OpenAI/Ollama API lỗi ({last_error})")

        if saw_network_error and round_idx + 1 < max_rounds:
            if _cancellable_sleep(float(config.retry_delay_sec) * (round_idx + 1), should_cancel):
                raise RuntimeError("Đã hủy theo yêu cầu.")
            continue
        break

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
    active_model = [config.model.strip() or (DEFAULT_GEMINI_MODELS[0] if config.provider == "gemini" else "qwen2.5:7b")]

    for b_idx in range(total_batches):
        if should_cancel and should_cancel():
            warnings.append("Đã dừng AI chuẩn hóa giữa chừng theo yêu cầu.")
            # Preserve remaining unprocessed entries untouched
            for rem in entries[b_idx * batch_size :]:
                out_entries.append(
                    SubtitleEntry(
                        len(out_entries) + 1, rem.start_ms, rem.end_ms, rem.text, rem.confidence, rem.crop_jpeg
                    )
                )
                changes.append(CleanChange("keep", rem.start_ms, rem.end_ms, rem.text, rem.text, "Chưa xử lý (đã dừng)"))
            break

        batch = entries[b_idx * batch_size : (b_idx + 1) * batch_size]
        if b_idx > 0 and config.provider == "gemini" and config.inter_batch_delay_sec > 0:
            if _cancellable_sleep(float(config.inter_batch_delay_sec), should_cancel):
                warnings.append("Đã dừng AI chuẩn hóa giữa chừng theo yêu cầu.")
                for rem in entries[b_idx * batch_size :]:
                    out_entries.append(
                        SubtitleEntry(
                            len(out_entries) + 1, rem.start_ms, rem.end_ms, rem.text, rem.confidence, rem.crop_jpeg
                        )
                    )
                    changes.append(CleanChange("keep", rem.start_ms, rem.end_ms, rem.text, rem.text, "Chưa xử lý (đã dừng)"))
                break

        if progress_cb:
            progress_cb(
                b_idx + 1,
                total_batches,
                f"Đang xử lý lô {b_idx + 1}/{total_batches} ({len(batch)} dòng — {active_model[0]})...",
            )

        payload = [{"id": i + 1, "text": item.text} for i, item in enumerate(batch)]

        try:
            if config.provider == "gemini":
                ai_items = _call_gemini_batch(
                    payload,
                    config,
                    key_cursor,
                    active_model,
                    warnings,
                    should_cancel=should_cancel,
                    status_cb=(lambda msg, _b=b_idx: progress_cb(_b + 1, total_batches, msg)) if progress_cb else None,
                )
            else:
                ai_items = _call_openai_compat_batch(payload, config, key_cursor, should_cancel=should_cancel)

            by_id: dict[int, dict[str, Any]] = {}
            for obj in ai_items:
                try:
                    item_id = int(obj["id"])
                    by_id[item_id] = obj
                except (KeyError, TypeError, ValueError):
                    continue

            for local_idx, orig in enumerate(batch, start=1):
                ai_obj = by_id.get(local_idx)
                if ai_obj is None or not orig.text.strip():
                    # Missing ID from AI output -> safely keep original
                    out_entries.append(
                        SubtitleEntry(
                            len(out_entries) + 1, orig.start_ms, orig.end_ms, orig.text, orig.confidence, orig.crop_jpeg
                        )
                    )
                    changes.append(CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, orig.text, "Giữ nguyên"))
                    continue

                drop_flag = bool(ai_obj.get("drop", False))
                new_text = str(ai_obj.get("text", "")).strip()
                if not ai_change_is_safe(orig.text, new_text, drop_flag):
                    out_entries.append(
                        SubtitleEntry(
                            len(out_entries) + 1, orig.start_ms, orig.end_ms, orig.text, orig.confidence, orig.crop_jpeg
                        )
                    )
                    changes.append(
                        CleanChange("keep", orig.start_ms, orig.end_ms, orig.text, orig.text, "Giữ nguyên (AI định xóa/đổi câu đọc rõ)")
                    )
                    continue
                if drop_flag or not new_text:
                    removed_count += 1
                    changes.append(
                        CleanChange("removed", orig.start_ms, orig.end_ms, orig.text, "", "AI loại bỏ dòng rác")
                    )
                    continue

                out_entries.append(
                    SubtitleEntry(
                        len(out_entries) + 1, orig.start_ms, orig.end_ms, new_text, orig.confidence, orig.crop_jpeg
                    )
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
        except FatalAIConfigError as exc:
            # Stop immediately on model-not-found / invalid-key errors instead of repeating for every batch
            warnings.append(str(exc))
            for rem in entries[b_idx * batch_size :]:
                out_entries.append(
                    SubtitleEntry(
                        len(out_entries) + 1, rem.start_ms, rem.end_ms, rem.text, rem.confidence, rem.crop_jpeg
                    )
                )
                changes.append(
                    CleanChange("keep", rem.start_ms, rem.end_ms, rem.text, rem.text, "Giữ nguyên (lỗi cấu hình AI)")
                )
            break
        except Exception as exc:
            warnings.append(f"Lô {b_idx + 1}/{total_batches} giữ nguyên bản gốc do lỗi: {exc}")
            for orig in batch:
                out_entries.append(
                    SubtitleEntry(
                        len(out_entries) + 1, orig.start_ms, orig.end_ms, orig.text, orig.confidence, orig.crop_jpeg
                    )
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
        used_model=active_model[0],
    )

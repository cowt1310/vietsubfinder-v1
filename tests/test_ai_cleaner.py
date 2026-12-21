"""TDD tests for AI subtitle proofreader, multi-key rotation, and out-of-repo settings."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from vsf_core.ai_cleaner import (
    AICleanerConfig,
    get_user_settings_path,
    list_available_models,
    load_cleaner_settings,
    parse_api_keys,
    proofread_subtitles_with_ai,
    save_cleaner_settings,
)
from vsf_core.models import SubtitleEntry


def test_parse_api_keys_deduplicates_multiline_and_commas() -> None:
    raw = "\n  AIzaKey1  \nAIzaKey2, AIzaKey1\n\n  AIzaKey3  \n"
    assert parse_api_keys(raw) == ["AIzaKey1", "AIzaKey2", "AIzaKey3"]


def test_settings_stored_outside_repo_and_roundtrip(tmp_path: Path) -> None:
    default_path = get_user_settings_path()
    # Must NEVER reside inside the git workspace d:\VideoSubFinder
    assert "videosubfinder\\settings" not in str(default_path).lower()

    cfg_file = tmp_path / "settings.json"
    payload = {
        "provider": "gemini",
        "model": "gemini-2.5-pro",
        "api_keys_text": "AIzaDemo1\nAIzaDemo2",
        "watermark_keywords": ["hhpanda.me", "subteam"],
    }
    save_cleaner_settings(payload, cfg_file)
    loaded = load_cleaner_settings(cfg_file)
    assert loaded["model"] == "gemini-2.5-pro"
    assert loaded["api_keys_text"] == "AIzaDemo1\nAIzaDemo2"


def test_gemini_proofread_preserves_timestamps_and_rotates_on_429() -> None:
    entries = [
        SubtitleEntry(1, 1000, 2500, "Khống hổ là đồ đệ của Khoái Thủ Chầm Vương", 0.90),
        SubtitleEntry(2, 3000, 3400, "VêO GỐN COG SHU đẾ", 0.60),
        SubtitleEntry(3, 4000, 5800, "Tôi cho ôngmộtcở hội rattầy", 0.80),
    ]

    resp_429 = MagicMock(status_code=429, text="Quota exceeded")
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                [
                                    {"id": 1, "text": "Không hổ là đồ đệ của Khoái Thủ Châm Vương", "drop": False},
                                    {"id": 2, "text": "", "drop": True},
                                    {"id": 3, "text": "Tôi cho ông một cơ hội ra tay", "drop": False},
                                ],
                                ensure_ascii=False,
                            )
                        }
                    ]
                }
            }
        ]
    }

    cfg = AICleanerConfig(
        provider="gemini",
        api_keys=["AIzaKeyExhausted", "AIzaKeyHealthy"],
        model="gemini-2.5-pro",
        batch_size=35,
    )

    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[resp_429, resp_ok]) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 2
    assert mock_post.call_args_list[0].kwargs["headers"]["x-goog-api-key"] == "AIzaKeyExhausted"
    assert mock_post.call_args_list[1].kwargs["headers"]["x-goog-api-key"] == "AIzaKeyHealthy"
    # The key must never appear in the URL or query string (it would leak into error messages/logs)
    for call in mock_post.call_args_list:
        assert "key" not in (call.kwargs.get("params") or {})
        assert "AIza" not in str(call.args[0] if call.args else call.kwargs.get("url", ""))

    assert len(report.entries) == 2
    assert report.entries[0].text == "Không hổ là đồ đệ của Khoái Thủ Châm Vương"
    assert report.entries[0].start_ms == 1000 and report.entries[0].end_ms == 2500
    assert report.entries[1].text == "Tôi cho ông một cơ hội ra tay"
    assert report.entries[1].start_ms == 4000 and report.entries[1].end_ms == 5800
    assert report.removed_count == 1
    assert report.edited_count == 2


def test_openai_compatible_ollama_parses_fenced_json() -> None:
    entries = [SubtitleEntry(1, 500, 1800, "Hôm quatổichủ quan qưá", 0.85)]
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '```json\n[{"id": 1, "text": "Hôm qua tôi chủ quan quá", "drop": false}]\n```'
                }
            }
        ]
    }
    cfg = AICleanerConfig(
        provider="openai_compatible",
        api_keys=[],
        model="qwen2.5:7b",
        base_url="http://localhost:11434/v1",
    )
    with patch("vsf_core.ai_cleaner.requests.post", return_value=resp_ok):
        report = proofread_subtitles_with_ai(entries, cfg)

    assert len(report.entries) == 1
    assert report.entries[0].text == "Hôm qua tôi chủ quan quá"
    assert report.entries[0].start_ms == 500 and report.entries[0].end_ms == 1800


def test_ai_batch_failure_preserves_original_entries_with_warning() -> None:
    entries = [
        SubtitleEntry(1, 1000, 2000, "Câu gốc 1", 0.90),
        SubtitleEntry(2, 2500, 3500, "Câu gốc 2", 0.90),
    ]
    bad_resp = MagicMock(status_code=200)
    bad_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "NOT VALID JSON AT ALL"}]}}]
    }
    cfg = AICleanerConfig(provider="gemini", api_keys=["AIzaTest"], model="gemini-2.5-flash")
    with patch("vsf_core.ai_cleaner.requests.post", return_value=bad_resp):
        report = proofread_subtitles_with_ai(entries, cfg)

    assert [e.text for e in report.entries] == ["Câu gốc 1", "Câu gốc 2"]
    assert len(report.warnings) == 1


def test_list_available_models_gemini_filters_and_sorts() -> None:
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "models": [
            {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-2.5-flash-preview-tts", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-4-argon", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-4-carbon", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
        ]
    }
    cfg = AICleanerConfig(provider="gemini", api_keys=["AIzaTest"])
    with patch("vsf_core.ai_cleaner.requests.get", return_value=resp):
        models = list_available_models(cfg)

    assert "embedding-001" not in models
    assert "gemini-2.5-flash-preview-tts" not in models
    assert models[0] == "gemini-3.5-flash-lite"
    assert models.index("gemini-3.5-flash-lite") < models.index("gemini-4-carbon")
    assert models.index("gemini-4-carbon") < models.index("gemini-4-argon")


def test_gemini_free_tier_limit_zero_gives_clear_vietnamese_guidance() -> None:
    entries = [SubtitleEntry(i, i * 1000, i * 1000 + 800, f"Câu số {i}", 0.9) for i in range(1, 13)]
    resp_429 = MagicMock(status_code=429)
    resp_429.json.return_value = {
        "error": {
            "code": 429,
            "message": "Quota exceeded for metric: generate_content_free_tier_requests, limit: 0, model: gemini-4-neon",
        }
    }
    resp_429.text = json.dumps(resp_429.json.return_value)

    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.FreeKey"], model="gemini-4-neon", batch_size=5)
    with patch("vsf_core.ai_cleaner.requests.post", return_value=resp_429) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 1
    assert len(report.warnings) == 1
    assert "Free Tier = 0" in report.warnings[0]
    assert "gemini-3.5-flash-lite" in report.warnings[0]


def test_gemini_404_auto_switches_to_google_recommended_model() -> None:
    entries = [SubtitleEntry(1, 1000, 2200, "Tôi cho ôngmộtcở hội rattầy", 0.85)]
    resp_404 = MagicMock(status_code=404)
    resp_404.json.return_value = {
        "error": {
            "code": 404,
            "message": "This model models/gemini-4-argon is no longer available to new users. "
            "Please update your code to use models/gemini-4-carbon for the latest features and improvements.",
        }
    }
    resp_404.text = json.dumps(resp_404.json.return_value)

    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                [{"id": 1, "text": "Tôi cho ông một cơ hội ra tay", "drop": False}],
                                ensure_ascii=False,
                            )
                        }
                    ]
                }
            }
        ]
    }

    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.TestKey"], model="gemini-4-argon", batch_size=35)
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[resp_404, resp_ok]) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 2
    assert "gemini-4-argon:generateContent" in mock_post.call_args_list[0].args[0]
    assert "gemini-4-carbon:generateContent" in mock_post.call_args_list[1].args[0]
    assert report.used_model == "gemini-4-carbon"
    assert report.entries[0].text == "Tôi cho ông một cơ hội ra tay"
    assert report.edited_count == 1
    assert any("gemini-4-carbon" in w for w in report.warnings)


def test_gemini_404_unknown_model_stops_immediately_with_helpful_hint() -> None:
    # 12 entries with batch_size=5 -> 3 batches; unknown 404 with no suggested model stops after 1 call
    entries = [SubtitleEntry(i, i * 1000, i * 1000 + 800, f"Câu số {i}", 0.9) for i in range(1, 13)]
    resp_404 = MagicMock(status_code=404)
    resp_404.json.return_value = {
        "error": {"code": 404, "message": "models/gemini-nonexistent is not found for API version v1beta."}
    }
    resp_404.text = json.dumps(resp_404.json.return_value)

    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.TestKey"], model="gemini-nonexistent", batch_size=5)
    with patch("vsf_core.ai_cleaner.requests.post", return_value=resp_404) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 1
    assert len(report.entries) == 12
    assert len(report.warnings) == 1
    assert "Tải model" in report.warnings[0]


def test_gemini_503_high_demand_retries_and_succeeds() -> None:
    entries = [SubtitleEntry(1, 1000, 2200, "Phía Hàny cóthay đổi tuyển thủ không?", 0.9)]
    resp_503 = MagicMock(status_code=503)
    resp_503.json.return_value = {
        "error": {"code": 503, "message": "This model is currently experiencing high demand."}
    }
    resp_503.text = json.dumps(resp_503.json.return_value)

    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                [{"id": 1, "text": "Phía Hàn y có thay đổi tuyển thủ không?", "drop": False}],
                                ensure_ascii=False,
                            )
                        }
                    ]
                }
            }
        ]
    }

    cfg = AICleanerConfig(
        provider="gemini",
        api_keys=["AQ.SingleKey"],
        model="gemini-3.5-flash-lite",
        max_transient_retries=2,
        retry_delay_sec=0.0,
    )
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[resp_503, resp_ok]) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 2
    assert report.warnings == []
    assert report.entries[0].text == "Phía Hàn y có thay đổi tuyển thủ không?"
    assert report.edited_count == 1


def test_gemini_prolonged_503_falls_back_to_alternate_flash_lite() -> None:
    entries = [SubtitleEntry(1, 1000, 2200, "Khống hổ là đồ đệ", 0.9)]
    resp_503 = MagicMock(status_code=503)
    resp_503.json.return_value = {"error": {"code": 503, "message": "High demand"}}
    resp_503.text = json.dumps(resp_503.json.return_value)

    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps([{"id": 1, "text": "Không hổ là đồ đệ", "drop": False}], ensure_ascii=False)}]
                }
            }
        ]
    }

    cfg = AICleanerConfig(
        provider="gemini",
        api_keys=["AQ.SingleKey"],
        model="gemini-3.5-flash-lite",
        max_transient_retries=1,
        retry_delay_sec=0.0,
        inter_batch_delay_sec=0.0,
    )
    # 2 attempts on gemini-3.5-flash-lite return 503 -> falls back to gemini-2.5-flash-lite -> succeeds!
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[resp_503, resp_503, resp_ok]) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 3
    assert "gemini-2.5-flash-lite:generateContent" in mock_post.call_args_list[2].args[0]
    assert report.entries[0].text == "Không hổ là đồ đệ"
    assert report.edited_count == 1
    assert any("gemini-2.5-flash-lite" in w for w in report.warnings)



def test_gemini_timeout_rotates_key_and_retries_without_leaking_key() -> None:
    import requests as _rq

    entries = [SubtitleEntry(1, 1000, 2000, "Xin chao", 0.9)]
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '[{"id": 1, "text": "Xin chào", "drop": false}]'}]}}]
    }
    secret = "AIzaSecretKeyTimeout123"
    leaky = _rq.ConnectionError(f"Max retries exceeded with url: /v1beta/models/x?key={secret}")
    cfg = AICleanerConfig(provider="gemini", api_keys=[secret, "AIzaSecondKey456"], retry_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[_rq.Timeout("read timed out"), leaky, resp_ok]) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 3
    assert report.entries[0].text == "Xin chào"
    assert report.entries[0].start_ms == 1000 and report.entries[0].end_ms == 2000
    assert not any(secret in w for w in report.warnings)


def test_gemini_persistent_network_failure_keeps_batch_and_hides_key() -> None:
    import requests as _rq

    entries = [SubtitleEntry(1, 1000, 2000, "Xin chao", 0.9)]
    secret = "AIzaSecretKeyOffline789"
    cfg = AICleanerConfig(provider="gemini", api_keys=[secret], retry_delay_sec=0.0, max_transient_retries=2)
    err = _rq.ConnectionError(f"HTTPSConnectionPool url: /v1beta/models/x?key={secret}")
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=err) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 3  # 1 try + 2 retries
    assert report.entries[0].text == "Xin chao"
    assert report.warnings and not any(secret in w for w in report.warnings)


def test_openai_compatible_retries_after_timeout() -> None:
    import requests as _rq

    entries = [SubtitleEntry(1, 500, 1800, "Hom qua", 0.85)]
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {"choices": [{"message": {"content": '[{"id": 1, "text": "Hôm qua"}]'}}]}
    cfg = AICleanerConfig(provider="openai_compatible", api_keys=[], retry_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[_rq.Timeout("slow model load"), resp_ok]) as mock_post:
        report = proofread_subtitles_with_ai(entries, cfg)

    assert mock_post.call_count == 2
    assert report.entries[0].text == "Hôm qua"


def test_list_available_models_sends_key_in_header() -> None:
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"models": []}
    cfg = AICleanerConfig(provider="gemini", api_keys=["AIzaListKey"])
    with patch("vsf_core.ai_cleaner.requests.get", return_value=resp) as mock_get:
        list_available_models(cfg)
    kwargs = mock_get.call_args.kwargs
    assert kwargs["headers"]["x-goog-api-key"] == "AIzaListKey"
    assert "key" not in kwargs.get("params", {})


def test_ai_answers_cannot_delete_or_swap_clean_ocr_lines(monkeypatch) -> None:
    """Tru Tien 98 regression: AI dropped 'Dù phải lấy mạng mình ra đổi' and put the next line 'Đừng sợ' on 'Là ta'."""
    import vsf_core.ai_cleaner as ai
    from vsf_core.models import SubtitleEntry

    answers = {
        1: {"text": "", "drop": True},  # clean line -> must stay
        2: {"text": "Đừng sợ", "drop": False},  # unrelated text (id shift) -> must stay "Là ta"
        3: {"text": "Nếu người gặp nguy hiểm là huynh", "drop": False},  # real fix -> applied
        4: {"text": "", "drop": True},  # OCR garbage -> dropped
        5: {"text": "", "drop": True},  # watermark -> dropped
    }
    monkeypatch.setattr(
        ai, "_call_gemini_batch", lambda payload, *a, **k: [{"id": p["id"], **answers[p["id"]]} for p in payload]
    )
    texts = ["Dù phải lấy mạng mình ra đổi", "Là ta", "Nế gười gặp nguy hiểm nhuynh", "p22", "[Vietsub bởi HHPANDA.ME]"]
    rep = ai.proofread_subtitles_with_ai(
        [SubtitleEntry(i + 1, i * 2000, i * 2000 + 1000, t, 0.9) for i, t in enumerate(texts)],
        ai.AICleanerConfig(api_keys=["k"], inter_batch_delay_sec=0),
    )
    assert [e.text for e in rep.entries] == ["Dù phải lấy mạng mình ra đổi", "Là ta", "Nếu người gặp nguy hiểm là huynh"]


def test_ai_may_fix_spelling_but_not_reword_clean_lines() -> None:
    from vsf_core.ai_cleaner import ai_change_is_safe

    allowed = [
        ("Nế gười gặp nguy hiểm nhuynh", "Nếu người gặp nguy hiểm là huynh"),
        ("đà ta", "Là ta"),
        ("Tà đến rồi", "Ta đến rồi"),
        ("Ta cũng cam lòng", "ta cũng cam lòng."),
        ("Chắc là có r", "Chắc là có"),
    ]
    reworded = [  # Tru Tien 98: AI changed meaning of correctly read lines
        ("Dù gặp cô lúc nào", "Dù gặp bất cứ lúc nào"),
        ("tựa cửa sổ ngắm trăng", "tựa cửa ngóng trông trăng"),
        ("cô tiêu đời", "coi như tiêu đời"),
    ]
    assert all(ai_change_is_safe(o, n, False) for o, n in allowed)
    assert not any(ai_change_is_safe(o, n, False) for o, n in reworded)
    assert not any(ai_change_is_safe(o, n, False, has_image=True) for o, n in reworded)

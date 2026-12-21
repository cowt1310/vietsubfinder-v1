"""TDD tests for Hybrid AI Vision contact-sheet subtitle cleaner (vsf_core/vision_cleaner.py)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np

from vsf_core.ai_cleaner import AICleanerConfig
from vsf_core.models import ROIBox, SubtitleEntry
from vsf_core.vision_cleaner import (
    build_contact_sheet_jpeg,
    encode_crop_jpeg,
    is_suspect_for_vision,
    proofread_subtitles_with_hybrid_vision,
)


def _make_sample_crop_jpeg(text: str = "SUB", w: int = 640, h: int = 64) -> bytes:
    img = np.full((h, w, 3), (35, 50, 70), dtype=np.uint8)
    cv2.putText(img, text, (40, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    jpg = encode_crop_jpeg(img)
    assert jpg is not None
    return jpg


def test_encode_crop_jpeg_and_build_contact_sheet_dimensions() -> None:
    wide = np.zeros((100, 1600, 3), dtype=np.uint8)
    jpg = encode_crop_jpeg(wide, max_width=960)
    assert jpg is not None
    dec = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None
    assert dec.shape[1] == 960

    items = [(i, _make_sample_crop_jpeg(f"LINE {i}")) for i in range(1, 5)]
    sheet_bytes = build_contact_sheet_jpeg(items, target_width=960)
    sheet = cv2.imdecode(np.frombuffer(sheet_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert sheet is not None
    assert sheet.shape[1] == 76 + 960  # left yellow-badge gutter + strip width
    assert sheet.shape[0] >= 4 * 52


def test_is_suspect_for_vision_flags_garbled_glued_and_low_conf_only() -> None:
    clean_high = SubtitleEntry(1, 0, 1000, "Tôi còn không nhìn rõ châm trong tay cô ấy", confidence=0.96)
    short_real_word = SubtitleEntry(2, 0, 600, "Ai?", confidence=0.96)
    glued = SubtitleEntry(3, 1000, 2000, "Tôi cho ôngmộtcở hội rattầy", confidence=0.92)
    garbled = SubtitleEntry(4, 2000, 3000, "Tẫt cảtkọpIệ", confidence=0.91)
    low_conf = SubtitleEntry(5, 3000, 4000, "Châm bằng hai tay", confidence=0.72)
    brief_single_letter = SubtitleEntry(6, 4000, 4600, "À", confidence=0.95)

    assert not is_suspect_for_vision(clean_high)
    assert not is_suspect_for_vision(short_real_word)
    assert is_suspect_for_vision(glued)
    assert is_suspect_for_vision(garbled)
    assert is_suspect_for_vision(low_conf)
    assert is_suspect_for_vision(brief_single_letter)


def test_hybrid_vision_rescues_suspects_with_image_and_polishes_rest_with_text() -> None:
    c1 = _make_sample_crop_jpeg("Khong ho")
    c2 = _make_sample_crop_jpeg("Tat ca hop le")
    c3 = _make_sample_crop_jpeg("blank")
    entries = [
        # Clean + high confidence -> goes to text polish pass (not Vision!)
        SubtitleEntry(1, 1000, 2200, "Khống hổ là đồ đệ", confidence=0.95, crop_jpeg=c1),
        # Garbled -> goes to Vision pass -> rescued!
        SubtitleEntry(2, 3000, 4200, "Tẫt cảtkọpIệ", confidence=0.60, crop_jpeg=c2),
        # Pure noise -> goes to Vision pass -> dropped!
        SubtitleEntry(3, 5000, 5600, "_/-_", confidence=0.50, crop_jpeg=c3),
    ]

    resp_vision = MagicMock(status_code=200)
    resp_vision.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                [
                                    {"id": 1, "text": "Tất cả hợp lệ", "drop": False},
                                    {"id": 2, "text": "", "drop": True},
                                ],
                                ensure_ascii=False,
                            )
                        }
                    ]
                }
            }
        ]
    }
    resp_text = MagicMock(status_code=200)
    resp_text.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                [{"id": 1, "text": "Không hổ là đồ đệ", "drop": False}],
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
        api_keys=["AQ.TestKey"],
        model="gemini-3.5-flash-lite",
        inter_batch_delay_sec=0.0,
    )
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[resp_vision, resp_text]) as mock_post:
        report = proofread_subtitles_with_hybrid_vision(
            entries,
            cfg,
            mode="hybrid",
            polish_rest_with_text=True,
        )

    assert mock_post.call_count == 2
    # First call MUST contain inlineData JPEG contact sheet
    first_parts = mock_post.call_args_list[0].kwargs["json"]["contents"][0]["parts"]
    assert any("inlineData" in p for p in first_parts)
    # Second call MUST be text-only (no inlineData)
    second_parts = mock_post.call_args_list[1].kwargs["json"]["contents"][0]["parts"]
    assert not any("inlineData" in p for p in second_parts)

    assert len(report.entries) == 2
    assert report.entries[0].text == "Không hổ là đồ đệ"
    assert report.entries[0].start_ms == 1000 and report.entries[0].end_ms == 2200
    assert report.entries[0].crop_jpeg == c1
    assert report.entries[1].text == "Tất cả hợp lệ"
    assert report.entries[1].start_ms == 3000 and report.entries[1].end_ms == 4200
    assert report.entries[1].crop_jpeg == c2
    assert report.removed_count == 1
    assert report.edited_count == 2
    assert any("👁" in ch.reason for ch in report.changes)


def test_hybrid_vision_without_text_polish_uses_only_one_request() -> None:
    entries = [
        SubtitleEntry(1, 1000, 2200, "Câu đã rõ sẵn rồi", confidence=0.98, crop_jpeg=_make_sample_crop_jpeg("OK")),
        SubtitleEntry(2, 3000, 4200, "Tẫt cảtkọpIệ", confidence=0.60, crop_jpeg=_make_sample_crop_jpeg("FIX")),
    ]
    resp_vision = MagicMock(status_code=200)
    resp_vision.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps([{"id": 1, "text": "Tất cả hợp lệ", "drop": False}], ensure_ascii=False)}]
                }
            }
        ]
    }
    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.Key"], inter_batch_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", return_value=resp_vision) as mock_post:
        report = proofread_subtitles_with_hybrid_vision(
            entries, cfg, mode="hybrid", polish_rest_with_text=False
        )

    assert mock_post.call_count == 1
    assert [e.text for e in report.entries] == ["Câu đã rõ sẵn rồi", "Tất cả hợp lệ"]


def test_vision_extracts_crops_on_demand_from_video_when_srt_imported(tmp_path: Path) -> None:
    vid_path = tmp_path / "demo.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    for _ in range(20):
        frame = np.full((360, 640, 3), (30, 40, 50), dtype=np.uint8)
        cv2.putText(frame, "HELLO VISION", (120, 315), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    # Imported SRT entry has crop_jpeg=None!
    entries = [SubtitleEntry(1, 200, 1400, "H3ll0 V1s10n", confidence=1.0, crop_jpeg=None)]
    resp_vision = MagicMock(status_code=200)
    resp_vision.json.return_value = {
        "candidates": [
            {"content": {"parts": [{"text": json.dumps([{"id": 1, "text": "HELLO VISION", "drop": False}])}]}}
        ]
    }
    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.Key"], inter_batch_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", return_value=resp_vision) as mock_post:
        report = proofread_subtitles_with_hybrid_vision(
            entries,
            cfg,
            mode="vision_all",
            video_path=vid_path,
            roi=ROIBox(0.05, 0.72, 0.95, 0.96),
        )

    assert mock_post.call_count == 1
    assert report.entries[0].text == "HELLO VISION"
    assert report.entries[0].crop_jpeg is not None


def test_vision_falls_back_gracefully_to_text_when_no_crops_or_video() -> None:
    entries = [SubtitleEntry(1, 1000, 2000, "Tẫt cảtkọpIệ", confidence=0.5, crop_jpeg=None)]
    resp_text = MagicMock(status_code=200)
    resp_text.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": json.dumps([{"id": 1, "text": "Tất cả hợp lệ", "drop": False}], ensure_ascii=False)}]
                }
            }
        ]
    }
    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.Key"], inter_batch_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", return_value=resp_text) as mock_post:
        report = proofread_subtitles_with_hybrid_vision(entries, cfg, mode="hybrid")

    assert mock_post.call_count == 1
    assert report.entries[0].text == "Tất cả hợp lệ"
    assert any("Chưa có ảnh màu gốc" in w for w in report.warnings)


def test_subtitle_table_preserves_crop_jpeg_and_cleaner_dialog_vision_modes(monkeypatch) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    import vsf_ui.cleaner_dialog as dlg_mod
    from vsf_ui.subtitle_table import SubtitleTableWidget

    monkeypatch.setattr(dlg_mod, "load_cleaner_settings", lambda: {})
    monkeypatch.setattr(dlg_mod, "save_cleaner_settings", lambda data: None)

    app = QApplication.instance() or QApplication([])
    assert app is not None

    jpg = _make_sample_crop_jpeg("TEST")
    entries = [
        SubtitleEntry(1, 1000, 2000, "Câu rõ đẹp", confidence=0.96, crop_jpeg=jpg),
        SubtitleEntry(2, 3000, 4000, "Tẫt cảtkọpIệ", confidence=0.58, crop_jpeg=jpg),
    ]

    table = SubtitleTableWidget()
    table.replace_entries(entries)
    roundtrip = table.get_entries()
    assert len(roundtrip) == 2
    assert roundtrip[0].crop_jpeg == jpg
    assert abs(roundtrip[1].confidence - 0.58) < 1e-4

    dlg = dlg_mod.SubtitleCleanerDialog(roundtrip, language_hint="Tiếng Việt")
    try:
        assert dlg.combo_ai_mode.currentData() == "hybrid"
        assert "2/2 dòng" in dlg.lbl_vision_info.text()
        assert "1 câu mờ/lỗi" in dlg.lbl_vision_info.text()
        assert not dlg.chk_polish_text.isHidden()

        # Switching to vision_all or text_only updates chk_polish_text visibility cleanly
        dlg.combo_ai_mode.setCurrentIndex(dlg.combo_ai_mode.findData("vision_all"))
        assert dlg.chk_polish_text.isHidden()
        dlg.combo_ai_mode.setCurrentIndex(dlg.combo_ai_mode.findData("text_only"))
        assert dlg.lbl_vision_info.isHidden()
    finally:
        dlg.close()

    # Regression test: clicking 'Lọc rác & AI' in MainWindow with an open video must pass video_path & roi cleanly
    from vsf_core.detector import VideoMetadata
    from vsf_ui.main_window import MainWindow

    captured: dict = {}
    orig_exec = dlg_mod.SubtitleCleanerDialog.exec

    def _fake_exec(self_dlg):
        captured["video_path"] = self_dlg._video_path
        captured["roi"] = self_dlg._roi
        return dlg_mod.SubtitleCleanerDialog.DialogCode.Rejected

    monkeypatch.setattr(dlg_mod.SubtitleCleanerDialog, "exec", _fake_exec)
    win = MainWindow()
    try:
        win._video_meta = VideoMetadata("demo.mp4", 1280, 720, 25.0, 250, 10000)
        win.sub_table.replace_entries(entries)
        win.on_open_cleaner_dialog()
        assert captured["video_path"] == "demo.mp4"
        assert isinstance(captured["roi"], ROIBox)
    finally:
        monkeypatch.setattr(dlg_mod.SubtitleCleanerDialog, "exec", orig_exec)
        win.close()


def test_hybrid_vision_reads_sheets_in_parallel_one_worker_per_key() -> None:
    import threading
    import time

    entries = [
        SubtitleEntry(i + 1, i * 2000, i * 2000 + 1500, "Tẫt cảtkọpIệ", confidence=0.50, crop_jpeg=_make_sample_crop_jpeg("X"))
        for i in range(40)
    ]  # 40 suspects / 4 per sheet = 10 sheets
    live = [0]
    peak = [0]
    keys_used: list[str] = []
    lock = threading.Lock()

    def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            keys_used.append(headers["x-goog-api-key"])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        n = int(json["contents"][0]["parts"][0]["text"].split("đọc chính xác ")[1].split(" ")[0])
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": __import__("json").dumps(
                [{"id": k, "text": f"Câu {k}", "drop": False} for k in range(1, n + 1)], ensure_ascii=False)}]}}]
        }
        return resp

    cfg = AICleanerConfig(provider="gemini", api_keys=[f"AQ.K{i}" for i in range(5)], inter_batch_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=fake_post):
        report = proofread_subtitles_with_hybrid_vision(
            entries, cfg, mode="hybrid", polish_rest_with_text=False, vision_batch_size=4
        )

    assert peak[0] > 1  # sheets ran concurrently
    assert set(keys_used) == {f"AQ.K{i}" for i in range(5)}  # every key got work
    assert len(report.entries) == 40  # no cue lost, every sheet applied
    assert [(e.start_ms, e.end_ms) for e in report.entries] == [(x.start_ms, x.end_ms) for x in entries]
    assert all(e.text.startswith("Câu ") for e in report.entries)

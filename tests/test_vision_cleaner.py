"""TDD tests for the AI Vision subtitle cleaner (vsf_core/vision_cleaner.py)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest

from vsf_core.ai_cleaner import AICleanerConfig
from vsf_core.exporter import parse_srt
from vsf_core.models import ROIBox, SubtitleEntry
from vsf_core.vision_cleaner import (
    build_contact_sheet_jpeg,
    crop_of_cue,
    encode_crop_jpeg,
    is_suspect_for_vision,
    proofread_subtitles_with_vision,
)


def _make_sample_crop_jpeg(text: str = "SUB", w: int = 640, h: int = 64) -> bytes:
    img = np.full((h, w, 3), (35, 50, 70), dtype=np.uint8)
    cv2.putText(img, text, (40, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    jpg = encode_crop_jpeg(img)
    assert jpg is not None
    return jpg


def _answer(texts: dict[int, str], dropped: list[int] = ()) -> MagicMock:
    items = [{"id": i, "text": t, "drop": False} for i, t in texts.items()]
    items += [{"id": i, "text": "", "drop": True} for i in dropped]
    parts = [{"text": json.dumps(items, ensure_ascii=False)}]
    return MagicMock(status_code=200, json=lambda: {"candidates": [{"content": {"parts": parts}}]})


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


def test_vision_reads_every_line_from_its_picture_and_drops_noise() -> None:
    jpg = [_make_sample_crop_jpeg(t) for t in ("Khong ho", "Tat ca hop le", "blank")]
    entries = [
        SubtitleEntry(1, 1000, 2200, "Không hổ là đồ đệ", confidence=0.95, crop_jpeg=jpg[0]),
        SubtitleEntry(2, 3000, 4200, "Tẫt cảtkọpIệ", confidence=0.60, crop_jpeg=jpg[1]),
        SubtitleEntry(3, 5000, 5600, "_/-_", confidence=0.50, crop_jpeg=jpg[2]),
    ]
    reply = _answer({1: "Không hổ là đồ đệ", 2: "Tất cả hợp lệ"}, dropped=[3])
    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.TestKey"], inter_batch_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", return_value=reply) as mock_post:
        report = proofread_subtitles_with_vision(entries, cfg)

    # One request: what it changes was garbled, so there is nothing to look at again, and no text AI follows
    assert mock_post.call_count == 1
    assert [(e.start_ms, e.end_ms, e.text, e.crop_jpeg) for e in report.entries] == [
        (1000, 2200, "Không hổ là đồ đệ", jpg[0]),
        (3000, 4200, "Tất cả hợp lệ", jpg[1]),
    ]
    assert (report.removed_count, report.edited_count) == (1, 1)
    assert any("👁" in ch.reason for ch in report.changes)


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
        report = proofread_subtitles_with_vision(
            entries,
            cfg,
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
        report = proofread_subtitles_with_vision(entries, cfg)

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
        SubtitleEntry(1, 1000, 2000, "Câu rõ đẹp", confidence=0.999, crop_jpeg=jpg),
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
        assert [dlg.combo_ai_mode.itemData(i) for i in range(dlg.combo_ai_mode.count())] == ["vision_all", "text_only"]
        assert dlg.combo_ai_mode.currentData() == "vision_all"
        assert "2/2 dòng" in dlg.lbl_vision_info.text()

        dlg.combo_ai_mode.setCurrentIndex(dlg.combo_ai_mode.findData("text_only"))
        assert dlg.lbl_vision_info.isHidden()
    finally:
        dlg.close()

    # Settings saved when there still was a mode "hybrid"
    monkeypatch.setattr(dlg_mod, "load_cleaner_settings", lambda: {"ai_mode": "hybrid", "polish_rest_with_text": True})
    dlg = dlg_mod.SubtitleCleanerDialog(roundtrip, language_hint="Tiếng Việt")
    assert dlg.combo_ai_mode.currentData() == "vision_all"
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


def _read_again(entries: list[SubtitleEntry], *answers: dict[int, str]):
    """(what Gemini was sent, the texts afterwards); it gives `answers` in this order"""
    cfg = AICleanerConfig(provider="gemini", api_keys=["AQ.Key"], inter_batch_delay_sec=0.0)
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[_answer(a) for a in answers]) as post:
        report = proofread_subtitles_with_vision(entries, cfg)
    return [c.kwargs["json"] for c in post.call_args_list], [e.text for e in report.entries]


def test_gemini_gets_one_sharp_picture_per_line_with_its_number_before_it() -> None:
    crop = np.random.default_rng(1).integers(0, 255, (195, 1728, 3), np.uint8)
    entries = [SubtitleEntry(i, i * 1000, i * 1000 + 900, "Ta đến rồi", 0.9, encode_crop_jpeg(crop)) for i in range(3)]
    sent, _ = _read_again(entries, {1: "Ta đến rồi", 2: "Ta đến rồi", 3: "Ta đến rồi"})
    parts = sent[0]["contents"][0]["parts"]
    pictures = [i for i, p in enumerate(parts) if "inlineData" in p]
    assert [parts[i - 1]["text"] for i in pictures] == ["#1", "#2", "#3"]
    for i in pictures:
        jpg = np.frombuffer(base64.b64decode(parts[i]["inlineData"]["data"]), np.uint8)
        assert cv2.imdecode(jpg, cv2.IMREAD_COLOR).shape == crop.shape  # accents are a few pixels high: no shrinking


@pytest.mark.parametrize(
    "model, level", [("gemini-3.5-flash-lite", "MEDIUM"), ("gemini-4-carbon", "MEDIUM"), ("gemini-2.5-pro", "HIGH")]
)
def test_tokens_per_picture_fit_the_model(model, level) -> None:
    """Older models get 256 tokens at MEDIUM, too few for accents; newer ones read no better at HIGH, for twice the tokens."""
    cfg = AICleanerConfig(api_keys=["k"], model=model, inter_batch_delay_sec=0.0)
    rows = [SubtitleEntry(1, 0, 900, "Ta đến rồi", 0.9, _make_sample_crop_jpeg())]
    with patch("vsf_core.ai_cleaner.requests.post", return_value=_answer({1: "Ta đến rồi"})) as post:
        proofread_subtitles_with_vision(rows, cfg)
    assert post.call_args.kwargs["json"]["generationConfig"]["mediaResolution"] == "MEDIA_RESOLUTION_" + level


@pytest.mark.parametrize(
    "read, seen, result",
    [
        ("Mười.", "Mười...", "Mười..."),
        ("Là Diêu La..", "Là Diêu La…", "Là Diêu La..."),
        ("Hơi.. hơi nguy hiểm", "Hơi... hơi nguy hiểm", "Hơi... hơi nguy hiểm"),
        ("Mười", "Mười...", "Mười"),  # not even one dot was seen
        ("Mười...", "Mười.", "Mười..."),
        ("Mười!", "Mười.", "Mười!"),
        ("Ta đến rồi", "Ta đến rồi.", "Ta đến rồi"),
    ],
)
@pytest.mark.parametrize("confidence", [0.99, 0.9995])
def test_dots_that_the_scan_missed_come_from_the_picture(read, seen, result, confidence) -> None:
    _, texts = _read_again([SubtitleEntry(1, 0, 900, read, confidence, _make_sample_crop_jpeg())], {1: seen})
    assert texts == [result]


def test_accents_of_a_line_the_scan_is_certain_of_are_not_changed() -> None:
    entries = [SubtitleEntry(1, 0, 900, "Tuy Huyết Tổ vẫn chưa chết", 0.9995, _make_sample_crop_jpeg())]
    sent, texts = _read_again(entries, {1: "Tuy Huyết Tỏ vẫn chưa chết"})
    assert texts == ["Tuy Huyết Tổ vẫn chưa chết"] and len(sent) == 1


@pytest.mark.parametrize(
    "second, result",
    [
        ({1: "Trước nay chưa từng nghe nói"}, "Trước nay chưa từng nghe nói"),
        ({1: "Trước nay chưa từng nghe nổi"}, "Trước nay chưa từng nghe nổi"),
        ({1: "Trước nay chưa từng nghe nơi"}, "Trước nay chưa từng nghe nói"),  # it is guessing
        ({1: ""}, "Trước nay chưa từng nghe nói"),
        ({}, "Trước nay chưa từng nghe nói"),
    ],
)
def test_a_line_that_reads_well_changes_only_when_a_second_look_confirms_it(second, result) -> None:
    jpg = _make_sample_crop_jpeg()
    entries = [
        SubtitleEntry(1, 0, 900, "Ta đến rồi", 0.99, jpg),
        SubtitleEntry(2, 1000, 1900, "Trước nay chưa từng nghe nói", 0.99, jpg),
    ]
    sent, texts = _read_again(entries, {1: "Ta đến rồi", 2: "Trước nay chưa từng nghe nổi"}, second)
    assert texts == ["Ta đến rồi", result]
    parts = sent[1]["contents"][0]["parts"]
    assert sum("inlineData" in p for p in parts) == 1  # only the line in question, with both spellings
    asked = " ".join(p.get("text", "") for p in parts)
    assert "nghe nói" in asked and "nghe nổi" in asked


def test_line_of_an_srt_file_is_never_certain_even_with_a_picture() -> None:
    row = parse_srt("1\n00:00:01,000 --> 00:00:02,000\nTự khắc có thể đạt tới Ấm Hư\n")[0]
    row.crop_jpeg = _make_sample_crop_jpeg()  # cut from the video that is open
    right = {1: "Tự khắc có thể đạt tới Âm Hư"}
    assert _read_again([row], right, right)[1] == ["Tự khắc có thể đạt tới Âm Hư"]


@pytest.mark.parametrize(
    "read, seen, second, result",
    [
        ("Tập 152 Hồ Nai vên", "Tập 152: Hộ Nguyên", "Tập 152: Hộ Nguyên", "Tập 152: Hộ Nguyên"),
        ("Tập 152 Hồ Nai vên", "Tập 152: Hộ Nguyên", "", "Tập 152 Hồ Nai vên"),
        ("À, ta không quên đâu", "Ta không quên đâu", None, "À, ta không quên đâu"),  # a word would be lost: not even asked
        ("Ta không quên đâu", "Ngươi mau đi theo hắn", None, "Ta không quên đâu"),  # another sentence
        ("Ta sẽ mở đại trận ra", "- Ta sẽ mở đại trận ra", None, "Ta sẽ mở đại trận ra"),  # that dash told two speakers apart
        ("Ta sẽ mở đại trận ra", "- Vì tiên thuật - Ta sẽ mở đại trận ra", None, "Ta sẽ mở đại trận ra"),  # and a line beside it
    ],
)
def test_words_that_the_scan_garbled_change_when_two_looks_agree(read, seen, second, result) -> None:
    answers = [{1: seen}] + ([] if second is None else [{1: second}])
    sent, texts = _read_again([SubtitleEntry(1, 0, 900, read, 0.99, _make_sample_crop_jpeg())], *answers)
    assert texts == [result] and len(sent) == len(answers)


def test_lines_without_an_answer_are_asked_about_once_more() -> None:
    jpg = _make_sample_crop_jpeg()
    entries = [SubtitleEntry(i, i * 1000, i * 1000 + 900, "Tẫt cảtkọpIệ", 0.5, jpg) for i in range(1, 4)]
    sent, texts = _read_again(entries, {1: "Câu một", 3: "Câu ba"}, {1: "Câu hai"})
    assert texts == ["Câu một", "Câu hai", "Câu ba"]
    assert sum("inlineData" in p for p in sent[1]["contents"][0]["parts"]) == 1

    broken = MagicMock(status_code=200)
    broken.json.return_value = {"candidates": [{"content": {"parts": [{"text": '[{"id": 1, "text": "C\\u00zz"}]'}]}}]}
    cfg = AICleanerConfig(api_keys=["k"], inter_batch_delay_sec=0.0)
    whole = _answer({1: "Câu một", 2: "Câu hai", 3: "Câu ba"})
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[broken, whole]):
        report = proofread_subtitles_with_vision(entries, cfg)
    assert [e.text for e in report.entries] == ["Câu một", "Câu hai", "Câu ba"] and report.warnings == []
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=[broken, broken]) as post:
        report = proofread_subtitles_with_vision(entries, cfg)
    assert [e.text for e in report.entries] == ["Tẫt cảtkọpIệ"] * 3 and post.call_count == 2
    assert len(report.warnings) == 1


def test_picture_of_two_rows_reaches_above_the_region() -> None:
    frame = np.zeros((1000, 1000, 3), np.uint8)
    region = ROIBox(0.1, 0.72, 0.9, 0.96)
    assert crop_of_cue(frame, region, "Một dòng").shape[:2] == (240, 800)
    assert crop_of_cue(frame, region, "Hai\ndòng").shape[:2] == (360, 800)
    assert crop_of_cue(frame, ROIBox(0.1, 0.05, 0.9, 0.2), "Hai\ndòng").shape[:2] == (200, 800)


def test_a_second_look_that_fails_changes_nothing() -> None:
    entries = [SubtitleEntry(1, 0, 900, "Trước nay chưa từng nghe nói", 0.99, _make_sample_crop_jpeg())]
    cfg = AICleanerConfig(api_keys=["k"], inter_batch_delay_sec=0.0, max_transient_retries=0)
    replies = [_answer({1: "Trước nay chưa từng nghe nổi"}), MagicMock(status_code=400, text="no", json=lambda: {})]
    with patch("vsf_core.ai_cleaner.requests.post", side_effect=replies):
        report = proofread_subtitles_with_vision(entries, cfg)
    assert [e.text for e in report.entries] == ["Trước nay chưa từng nghe nói"]


def test_vision_reads_sheets_in_parallel_one_worker_per_key() -> None:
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
        report = proofread_subtitles_with_vision(
            entries, cfg, vision_batch_size=4
        )

    assert peak[0] > 1  # sheets ran concurrently
    assert set(keys_used) == {f"AQ.K{i}" for i in range(5)}  # every key got work
    assert len(report.entries) == 40  # no cue lost, every sheet applied
    assert [(e.start_ms, e.end_ms) for e in report.entries] == [(x.start_ms, x.end_ms) for x in entries]
    assert all(e.text.startswith("Câu ") for e in report.entries)

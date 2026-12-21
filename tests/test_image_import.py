"""Tests for option 2: OCR a folder of saved subtitle images into SRT entries (vsf_core/image_import.py)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vsf_core.image_import import list_timed_images, parse_image_timing, run_image_import


def _write_png(path: Path) -> None:
    img = np.zeros((40, 200, 3), dtype=np.uint8)
    path.write_bytes(cv2.imencode(".png", img)[1].tobytes())


def test_parse_image_timing_reads_old_and_new_names() -> None:
    assert parse_image_timing("sub_0001_00_00_52_766") == (52_766, None)
    assert parse_image_timing("sub_0012_01_02_03_004__01_02_05_500") == (3_723_004, 3_725_500)
    assert parse_image_timing("random_photo") is None
    # Original VideoSubFinder RGBImages / other tools' timestamp names
    assert parse_image_timing("0_00_52_766__0_00_53_565_00000007100012800000000720") == (52_766, 53_565)
    assert parse_image_timing("00-01-02-003") == (62_003, None)
    assert parse_image_timing("IMG_20241221_123456") is None


def test_list_timed_images_sorts_and_guesses_missing_end(tmp_path: Path) -> None:
    for name in (
        "sub_0002_00_00_05_000.png",  # old: next starts at 6.0s -> end 6.0s
        "sub_0001_00_00_01_000__00_00_02_500.png",  # new: exact end
        "sub_0003_00_00_06_000.jpg",  # old, last: capped at 3s
        "notes.txt",
        "cover.png",
    ):
        _write_png(tmp_path / name)

    got = [(p.name, s, e) for p, s, e in list_timed_images(tmp_path)]
    assert got == [
        ("sub_0001_00_00_01_000__00_00_02_500.png", 1_000, 2_500),
        ("sub_0002_00_00_05_000.png", 5_000, 6_000),
        ("sub_0003_00_00_06_000.jpg", 6_000, 9_000),
    ]


class _FakeEngine:
    def __init__(self, texts: list[str]) -> None:
        self._texts = iter(texts)

    def recognize_crop(self, img, min_confidence: float = 0.45):
        text = next(self._texts)
        return text, (0.95 if text else 0.0)


def test_run_image_import_keeps_unreadable_images_for_manual_typing(tmp_path: Path) -> None:
    vn_dir = tmp_path / "Phim Tập 1_sub_images"  # Unicode path like real saves
    vn_dir.mkdir()
    _write_png(vn_dir / "sub_0001_00_00_01_000__00_00_02_000.png")
    _write_png(vn_dir / "sub_0002_00_00_03_000__00_00_04_000.png")

    added = []
    entries = run_image_import(vn_dir, _FakeEngine(["Xin chào", ""]), on_entry_added=added.append)

    assert [(e.index, e.start_ms, e.end_ms, e.text) for e in entries] == [
        (1, 1_000, 2_000, "Xin chào"),
        (2, 3_000, 4_000, ""),
    ]
    assert entries[1].confidence == 0.0
    assert all(e.crop_jpeg for e in entries)
    assert added == entries


def test_offline_clean_keeps_unreadable_image_rows_for_ai_vision() -> None:
    from vsf_core.cleaner import CleanOptions, clean_subtitles_offline
    from vsf_core.models import SubtitleEntry

    entries = [
        SubtitleEntry(1, 1_000, 2_000, "Xin chào", 0.95, b"jpg"),
        SubtitleEntry(2, 3_000, 4_000, "", 0.0, b"jpg"),
        SubtitleEntry(3, 4_100, 5_000, "", 0.0, b"jpg"),
    ]
    opts = CleanOptions()
    opts.preserve_gibberish_for_vision = True  # what the cleaner dialog sets when crops exist
    kept = clean_subtitles_offline(entries, opts).entries
    assert [(e.start_ms, e.end_ms, e.text) for e in kept] == [
        (1_000, 2_000, "Xin chào"),
        (3_000, 4_000, ""),
        (4_100, 5_000, ""),
    ]


def test_table_round_trip_keeps_empty_rows_and_srt_is_time_sorted() -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from vsf_core.exporter import format_srt
    from vsf_core.models import SubtitleEntry
    from vsf_ui.subtitle_table import SubtitleTableWidget

    _app = QApplication.instance() or QApplication([])
    table = SubtitleTableWidget()
    table.add_entry(SubtitleEntry(1, 5_000, 6_000, "Sau", 0.9, b"jpg"), auto_scroll=False)
    table.add_entry(SubtitleEntry(2, 3_000, 4_000, "", 0.0, b"jpg"), auto_scroll=False)
    table.add_entry(SubtitleEntry(3, 1_000, 2_000, "Trước", 0.9), auto_scroll=False)

    entries = table.get_entries()
    assert [e.text for e in entries] == ["Sau", "", "Trước"]  # unreadable image row survives for AI Vision
    assert entries[1].crop_jpeg == b"jpg"
    srt = format_srt(entries)
    assert srt.index("Trước") < srt.index("Sau")  # sorted by time, empty row skipped
    assert srt.startswith("1\n00:00:01,000")


def test_ai_text_pass_never_drops_rows_without_text(monkeypatch) -> None:
    import vsf_core.ai_cleaner as ai
    from vsf_core.models import SubtitleEntry

    monkeypatch.setattr(
        ai,
        "_call_gemini_batch",
        lambda payload, *a, **k: [{"id": p["id"], "text": "", "drop": True} for p in payload],
    )
    rep = ai.proofread_subtitles_with_ai(
        [SubtitleEntry(1, 1_000, 2_000, "", 0.0, b"jpg"), SubtitleEntry(2, 3_000, 4_000, "#%@~", 0.2)],
        ai.AICleanerConfig(api_keys=["k"], inter_batch_delay_sec=0),
    )
    assert [(e.start_ms, e.text) for e in rep.entries] == [(1_000, "")]


def test_import_without_ocr_loads_all_images_empty_and_fast(tmp_path: Path) -> None:
    from vsf_core.ocr_engine import SubtitleOCREngine

    _write_png(tmp_path / "sub_0001_00_00_01_000__00_00_02_000.png")
    _write_png(tmp_path / "sub_0002_00_00_03_000__00_00_04_000.png")
    engine = SubtitleOCREngine(language="images_only", prefer_gpu=False)  # what "Không OCR" uses
    entries = run_image_import(tmp_path, engine)
    assert [(e.start_ms, e.text, e.confidence) for e in entries] == [(1_000, "", 0.0), (3_000, "", 0.0)]
    assert all(e.crop_jpeg for e in entries)  # crops kept for AI Vision

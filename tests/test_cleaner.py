"""TDD tests for offline Vietnamese subtitle cleaner (vsf_core/cleaner.py)."""

from __future__ import annotations

import pytest

from vsf_core.cleaner import (
    CleanOptions,
    clean_subtitles_offline,
    clean_surface_noise,
    strip_vietnamese_accents,
    is_valid_vietnamese_syllable,
    vietnamese_cleanliness_score,
)
from vsf_core.models import SubtitleEntry


def test_strip_vietnamese_accents_handles_d_and_diacritics() -> None:
    assert strip_vietnamese_accents("Đồ đệ của Khoái Thủ Châm Vương") == "Do de cua Khoai Thu Cham Vuong"


def test_cleanliness_score_separates_real_vietnamese_from_ocr_gibberish() -> None:
    # Real Vietnamese lines (including short valid lines & missing-space glued lines) should score high
    for good in (
        "Tôi còn không nhìn rõ châm trong tay cô ấy",
        "Sếp Cẩu",
        "Sao nào?",
        "Tối lên",
        "Thấysao?",
        "Ông Hứa nửa người nửa ma mới cứu lửa trời",
        "Ông chuẩn bị xong 5 tỷ chưa?",
        "Số châm hợp lệ, 169 châm",
    ):
        assert vietnamese_cleanliness_score(good) >= 0.65, f"False negative on: {good}"

    # Pure symbols and heavy OCR gibberish from real SRT should score below threshold
    for bad in (
        "_/-_",
        "Tẫt cảtkọpIệ",
        "VêO GỐN COG SHU đẾ",
        "TrẦn Ghồ Đần yVữa Khhền Đứe",
        "raichoong4sh.s:",
        "bắ&$ĩĐiệp",
    ):
        assert vietnamese_cleanliness_score(bad) < 0.38, f"False positive on: {bad}"


def test_clean_surface_noise_strips_stray_artifacts() -> None:
    assert clean_surface_noise('Sao nào?"') == "Sao nào?"
    assert clean_surface_noise("/ Còn chưa thi đấu mà") == "Còn chưa thi đấu mà"
    assert clean_surface_noise("Đây là Thần: Châm Vương") == "Đây là Thần Châm Vương"
    assert clean_surface_noise("Phía-Hàny-có thay đổi") == "Phía Hàny có thay đổi"


def test_offline_cleaner_strips_watermark_subline_without_losing_valid_line() -> None:
    entries = [
        SubtitleEntry(1, 11200, 14680, "Tập 238\n[Vietsub bởi DemoSite]", 0.95),
        SubtitleEntry(2, 15000, 16000, "[Vietsub bởi DemoSite]", 0.92),
        SubtitleEntry(3, 16500, 17500, "Xem tại CUSTOMSITE.TV", 0.90),
    ]
    opts = CleanOptions(watermark_keywords=["vietsub bởi", "customsite.tv"])
    report = clean_subtitles_offline(entries, opts)
    assert len(report.entries) == 1
    assert report.entries[0].text == "Tập 238"
    assert report.removed_count == 2
    assert report.edited_count == 1


def test_distinct_sentences_with_extra_word_are_not_merged() -> None:
    """Regression test: 'Chàng ấy thế nào rồi?' followed by 'Giờ chàng ấy thế nào rồi?' must remain 2 cues."""
    from vsf_core.pipeline import are_texts_equivalent

    a = "Chàng ấy thế nào rồi?"
    b = "Giờ chàng ấy thế nào rồi?"
    assert not are_texts_equivalent(a, b)

    entries = [
        SubtitleEntry(1, 835320, 836280, a, 0.98),
        SubtitleEntry(2, 836600, 837600, b, 0.98),
    ]
    report = clean_subtitles_offline(entries, CleanOptions())
    assert len(report.entries) == 2
    assert [e.text for e in report.entries] == [a, b]


def test_offline_cleaner_removes_gibberish_and_merges_multi_cue_duplicates() -> None:
    entries = [
        SubtitleEntry(1, 38320, 38500, "_/-_", 0.65),  # 180ms short flash (< 250ms) -> removed
        SubtitleEntry(2, 49720, 49960, "Tuyển thủ Hàn ỳLý Trí Huyền", 0.85),
        SubtitleEntry(3, 49960, 51400, "Tuyển thủ Hàn y Lý Trí Huyền", 0.94),
        SubtitleEntry(4, 150200, 150440, "Châm phắp tốt quá", 0.90),
        SubtitleEntry(5, 151160, 151400, "Châm phắp tốt quá", 0.92),  # 720ms gap
        SubtitleEntry(6, 188560, 188920, "Hôm gưất cĩchủ quanguần", 0.72),
        SubtitleEntry(7, 188920, 189280, "Hôm guất ể:chủ quan gưắn", 0.74),
        SubtitleEntry(8, 189280, 189760, "Hóm quatểichủ quan guá", 0.78),
        SubtitleEntry(9, 189760, 190000, "Hóm quatttchủ quan quán", 0.75),
        SubtitleEntry(10, 221680, 222520, "Ông ta không đằm trềm nữa đầu", 0.80),
        SubtitleEntry(11, 222520, 222880, "Ông tà không dám lên nữa đâu", 0.91),
    ]
    # Pauses of up to 720 ms inside one line: only joined when the user widens the gap
    report = clean_subtitles_offline(entries, CleanOptions(merge_duplicates=True, max_merge_gap_ms=1500))

    # Expect: #1 (<250ms) removed, (#2+#3) merged, (#4+#5) merged, (#6..#9) merged, (#10+#11) merged -> 4 entries
    assert len(report.entries) == 4, f"Got {len(report.entries)}: {[e.text for e in report.entries]}"
    assert report.entries[0].text == "Tuyển thủ Hàn y Lý Trí Huyền"
    assert report.entries[0].start_ms == 49720 and report.entries[0].end_ms == 51400
    assert report.entries[1].start_ms == 150200 and report.entries[1].end_ms == 151400
    assert report.entries[2].start_ms == 188560 and report.entries[2].end_ms == 190000
    assert report.entries[3].text == "Ông tà không dám lên nữa đâu"
    assert report.entries[3].start_ms == 221680 and report.entries[3].end_ms == 222880
    assert [e.index for e in report.entries] == [1, 2, 3, 4]


def test_offline_cleaner_preserves_noisy_cues_at_least_250ms_as_suspect() -> None:
    """Recall-first contract: >=250ms noisy OCR cues ('/x', 'n:') are kept & flagged; only watermarks & <250ms noise drop."""
    entries = [
        SubtitleEntry(1, 10000, 10180, "_/-_", 0.50),  # 180ms flash -> removed
        SubtitleEntry(2, 15000, 16500, "[Vietsub bởi HHPANDA.ME]", 0.95),  # watermark -> always removed
        SubtitleEntry(3, 371560, 371999, "/x", 0.55),  # 439ms -> kept & flagged!
        SubtitleEntry(4, 840000, 840600, "n:", 0.52),  # 600ms -> kept & flagged!
    ]
    report = clean_subtitles_offline(entries, CleanOptions())
    assert len(report.entries) == 2
    assert [e.text for e in report.entries] == ["/x", "n:"]
    assert report.entries[0].start_ms == 371560 and report.entries[0].end_ms == 371999
    assert report.entries[1].start_ms == 840000 and report.entries[1].end_ms == 840600
    assert report.removed_count == 2
    suspect_changes = [c for c in report.changes if c.action == "keep" and c.reason.startswith("Nghi ngờ")]
    assert len(suspect_changes) == 2


def test_offline_cleaner_preserves_glued_dialogue_and_prefers_spaced_or_longer_cue() -> None:
    entries = [
        SubtitleEntry(1, 71920, 72520, "Thấysao?", 1.0),
        SubtitleEntry(2, 90760, 91120, "Độngycólện", 1.0),
        SubtitleEntry(3, 91480, 91960, "Đôngy cố lên", 1.0),
        SubtitleEntry(4, 163000, 163480, "Cắc người còn khộng giữ được", 1.0),
        SubtitleEntry(5, 164320, 165520, "Các người còn không giữ được", 1.0),
    ]
    report = clean_subtitles_offline(entries, CleanOptions(merge_duplicates=True, max_merge_gap_ms=1500))
    assert len(report.entries) == 3
    assert report.entries[0].text == "Thấysao?"
    assert report.entries[1].text == "Đôngy cố lên"
    assert report.entries[1].start_ms == 90760 and report.entries[1].end_ms == 91960
    assert report.entries[2].text == "Các người còn không giữ được"
    assert report.entries[2].start_ms == 163000 and report.entries[2].end_ms == 165520


def test_cleaner_dialog_and_main_window_undo_headless(monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless PySide6 smoke test for SubtitleCleanerDialog diff preview, key masking, and Undo."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    import vsf_ui.cleaner_dialog as dlg_mod
    from vsf_ui.cleaner_dialog import SubtitleCleanerDialog
    from vsf_ui.main_window import MainWindow

    saved_payloads: list[dict] = []
    monkeypatch.setattr(dlg_mod, "load_cleaner_settings", lambda: {})
    monkeypatch.setattr(dlg_mod, "save_cleaner_settings", lambda data: saved_payloads.append(dict(data)))

    app = QApplication.instance() or QApplication([])
    assert app is not None

    dirty_entries = [
        SubtitleEntry(1, 1000, 1180, "_/-_", 0.50),  # 180ms short flash -> removed
        SubtitleEntry(2, 2000, 2500, "/x", 0.55),  # 500ms suspect -> kept & flagged
        SubtitleEntry(3, 3000, 4000, "Tập 238\n[Vietsub bởi HHPANDA.ME]", 0.95),
        SubtitleEntry(4, 5000, 5400, "Châm phắp tốt quá", 0.85),
        SubtitleEntry(5, 5400, 6200, "Châm phắp tốt quá", 0.92),
    ]

    dlg = SubtitleCleanerDialog(dirty_entries, language_hint="Tiếng Việt")
    try:
        assert dlg.last_report is not None
        assert [e.text for e in dlg.cleaned_entries] == ["/x", "Tập 238", "Châm phắp tốt quá", "Châm phắp tốt quá"]
        assert dlg.preview_table.rowCount() == 3  # removed + suspect-kept + edited; equal lines are left alone
        assert dlg.btn_apply.isEnabled()

        # Verify multi-key input masking & toggle visibility
        assert not dlg.txt_keys_edit.isVisible()
        dlg._on_toggle_keys_visibility()
        assert dlg._keys_visible is True
        dlg.txt_keys_edit.setPlainText("AIzaSyTESTKEY1111111111\nAIzaSyTESTKEY2222222222")
        assert "Đã nạp 2 Key" in dlg.txt_keys_masked.text()
        assert "AIzaSyTESTKEY1111111111" not in dlg.txt_keys_masked.text()
        dlg._on_toggle_keys_visibility()
        assert dlg._keys_visible is False
    finally:
        dlg.close()

    # Verify MainWindow Undo stack restores exact pre-clean entries
    win = MainWindow()
    try:
        win.sub_table.replace_entries(dirty_entries)
        assert win.btn_clean_subs.isEnabled()
        assert not win.btn_undo.isEnabled()

        win._push_undo_snapshot()
        win.sub_table.replace_entries(dlg.cleaned_entries)
        assert len(win.sub_table.get_entries()) == 4
        assert win.btn_undo.isEnabled()

        win.on_undo_table()
        restored = win.sub_table.get_entries()
        assert len(restored) == 5
        assert restored[0].text == "_/-_"
        assert not win.btn_undo.isEnabled()
    finally:
        win.close()


def test_syllables_with_the_rhymes_uu_and_uyu_are_vietnamese():
    for word in ("Cứu!", "lưu", "hữu", "mưu", "cừu", "Tửu", "Khuỷu"):
        assert is_valid_vietnamese_syllable(word), word
    assert vietnamese_cleanliness_score("Cứu!") >= 0.7


def test_equal_lines_right_after_one_another_stay_two_lines_with_their_own_times() -> None:
    """The scan tells whether it was one line or two; the filter only sees the words and must not guess."""
    said = "Muốn đi khắp tứ đại Tiên Vực"
    entries = [SubtitleEntry(1, 507000, 508240, said, 0.99), SubtitleEntry(2, 508240, 509240, said, 0.99)]
    report = clean_subtitles_offline(entries)
    assert [(e.start_ms, e.end_ms, e.text) for e in report.entries] == [(507000, 508240, said), (508240, 509240, said)]
    assert report.merged_count == 0


def test_filter_window_does_not_join_lines_unless_told_to() -> None:
    from PySide6.QtWidgets import QApplication
    from vsf_ui.cleaner_dialog import SubtitleCleanerDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None
    dlg = SubtitleCleanerDialog([SubtitleEntry(1, 0, 1000, "Đi thôi", 0.99)])
    try:
        assert not dlg.chk_merge_dups.isChecked() and not dlg._build_offline_options().merge_duplicates
        dlg.chk_merge_dups.setChecked(True)
        assert dlg._build_offline_options().merge_duplicates
    finally:
        dlg.close()

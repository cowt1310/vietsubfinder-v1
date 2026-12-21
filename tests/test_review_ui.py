"""Headless PySide6 tests for live CropInspectorWidget, SubtitleReviewDialog, and HTML QC export."""

from __future__ import annotations

import os
from pathlib import Path
import cv2
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from vsf_core.models import SubtitleEntry
from vsf_core.vision_cleaner import encode_crop_jpeg
from vsf_ui.main_window import MainWindow
from vsf_ui.review_dialog import SubtitleReviewDialog, export_visual_qc_html


def _make_jpg(label: str) -> bytes:
    img = np.full((60, 480, 3), (30, 45, 65), dtype=np.uint8)
    cv2.putText(img, label, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    jpg = encode_crop_jpeg(img)
    assert jpg is not None
    return jpg


def test_export_visual_qc_html_embeds_base64_images(tmp_path: Path) -> None:
    entries = [
        SubtitleEntry(1, 1000, 2400, "Tất cả hợp lệ", 0.96, _make_jpg("LINE 1")),
        SubtitleEntry(2, 3000, 4500, "TrẦn Ghồ <test>", 0.55, None),
    ]
    out_file = export_visual_qc_html(entries, tmp_path / "qc_report.html", title="Tập 238")
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "Tập 238" in content
    assert "data:image/jpeg;base64," in content
    assert "Tất cả hợp lệ" in content
    assert "TrẦn Ghồ &lt;test&gt;" in content  # Properly HTML-escaped!


def test_main_window_live_crop_inspector_and_quick_edit() -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None

    j1 = _make_jpg("SUB ONE")
    j2 = _make_jpg("SUB TWO")
    entries = [
        SubtitleEntry(1, 1000, 2000, "Câu số một", 0.94, j1),
        SubtitleEntry(2, 3000, 4000, "Câu số hai", 0.72, j2),
    ]

    win = MainWindow()
    try:
        win.sub_table.replace_entries(entries)
        assert win.btn_review_subs.isEnabled()
        assert "Dòng #1/2" in win.crop_inspector.lbl_meta.text()
        assert win.crop_inspector.txt_edit.toPlainText() == "Câu số một"
        assert win.crop_inspector._raw_pixmap is not None

        # Edit text in live inspector -> table row updates immediately
        win.crop_inspector.txt_edit.setPlainText("Câu số một (đã sửa)")
        assert win.sub_table.get_entry_at(0).text == "Câu số một (đã sửa)"

        # Navigate next -> inspector displays row 2
        win.crop_inspector.navigateRequested.emit(1)
        assert "Dòng #2/2" in win.crop_inspector.lbl_meta.text()
        assert win.crop_inspector.txt_edit.toPlainText() == "Câu số hai"

        # Clicking 'Đối chiếu ảnh' with an open video must invoke SubtitleReviewDialog cleanly
        from vsf_core.detector import VideoMetadata
        import vsf_ui.review_dialog as rev_mod

        called = {}
        orig_exec = rev_mod.SubtitleReviewDialog.exec

        def _fake_exec(self_dlg):
            called["rows"] = self_dlg.table.rowCount()
            called["video"] = self_dlg._video_path
            return rev_mod.SubtitleReviewDialog.DialogCode.Rejected

        rev_mod.SubtitleReviewDialog.exec = _fake_exec  # type: ignore[assignment]
        try:
            win._video_meta = VideoMetadata("demo.mp4", 1280, 720, 25.0, 250, 10000)
            win.on_open_review_dialog()
            assert called == {"rows": 2, "video": "demo.mp4"}
        finally:
            rev_mod.SubtitleReviewDialog.exec = orig_exec  # type: ignore[assignment]
    finally:
        win.close()


def test_subtitle_review_dialog_filter_edit_delete_and_save() -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None

    entries = [
        SubtitleEntry(1, 1000, 2000, "Tôi còn không nhìn rõ châm trong tay cô ấy", 0.97, _make_jpg("GOOD")),
        SubtitleEntry(2, 3000, 4000, "Tẫt cảtkọpIệ", 0.52, _make_jpg("FIX")),
        SubtitleEntry(3, 5000, 5600, "_/-_", 0.40, _make_jpg("DEL")),
    ]

    dlg = SubtitleReviewDialog(entries)
    try:
        assert dlg.table.rowCount() == 3
        assert "Ảnh: 3" in dlg.lbl_summary.text()

        # Filter to suspect lines only -> row 0 hidden, rows 1 & 2 visible
        dlg.combo_filter.setCurrentIndex(dlg.combo_filter.findData("suspect"))
        assert dlg.table.isRowHidden(0)
        assert not dlg.table.isRowHidden(1)
        assert not dlg.table.isRowHidden(2)

        # Edit row 1 & mark row 2 for deletion
        dlg._editors[1].setPlainText("Tất cả hợp lệ")
        dlg._del_buttons[2].setChecked(True)
        assert "Sửa: 1" in dlg.lbl_summary.text()
        assert "Xóa: 1" in dlg.lbl_summary.text()

        reviewed = dlg.reviewed_entries
        assert len(reviewed) == 2
        assert reviewed[0].text == "Tôi còn không nhìn rõ châm trong tay cô ấy"
        assert reviewed[1].text == "Tất cả hợp lệ"
        assert reviewed[1].start_ms == 3000 and reviewed[1].end_ms == 4000
        assert reviewed[1].crop_jpeg is not None
    finally:
        dlg.close()


def test_subtitle_table_smart_sticky_auto_scroll() -> None:
    """Verify live extraction pauses auto-scroll when the user scrolls up or clicks a row to inspect."""
    from vsf_ui.subtitle_table import SubtitleTableWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None

    table = SubtitleTableWidget()
    table.resize(520, 220)
    table.show()
    app.processEvents()
    try:
        for i in range(30):
            table.add_entry(SubtitleEntry(i + 1, i * 1000, i * 1000 + 800, f"Dòng {i + 1}", 0.95), auto_scroll=True)
        app.processEvents()
        sb = table.verticalScrollBar()
        assert sb.maximum() > 0
        assert sb.value() == sb.maximum()

        # User scrolls up to inspect earlier rows -> appending new rows must NOT yank back to bottom
        sb.setValue(4)
        app.processEvents()
        assert sb.value() == 4
        assert table.btn_jump_latest.isVisible()
        for i in range(30, 40):
            table.add_entry(SubtitleEntry(i + 1, i * 1000, i * 1000 + 800, f"Dòng {i + 1}", 0.95), auto_scroll=True)
        app.processEvents()
        assert sb.value() == 4
        assert "+10" in table.btn_jump_latest.text()

        # Clicking the floating jump-to-latest button jumps to bottom, hides itself, AND keeps following
        # every subsequent streamed row (with Qt event-loop ticks in between, matching real live scans!)
        table.btn_jump_latest.click()
        app.processEvents()
        assert sb.value() == sb.maximum()
        assert not table.btn_jump_latest.isVisible()

        for i in range(40, 52):
            table.add_entry(
                SubtitleEntry(i + 1, i * 1000, i * 1000 + 800, f"Dòng mới {i + 1}", 0.95),
                auto_scroll=True,
            )
            app.processEvents()
            assert sb.value() == sb.maximum(), f"Stopped auto-scrolling at row {i + 1}"
            assert not table.btn_jump_latest.isVisible()

        # Clicking a row pauses sticky auto-scroll even if scrollbar happened to be at the bottom
        table._on_cell_clicked(45, table.COL_TEXT)
        prev_val = sb.value()
        for i in range(52, 61):
            table.add_entry(SubtitleEntry(i + 1, i * 1000, i * 1000 + 800, f"Dòng {i + 1}", 0.95), auto_scroll=True)
            app.processEvents()
        assert sb.value() == prev_val
        assert table.btn_jump_latest.isVisible()
        assert "+9" in table.btn_jump_latest.text()

        # Real mouse clicks: select a row, then press the jump button. The button must not take focus,
        # or hiding it hands focus back to the table, which scrolls back to the selected row.
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        sb.setValue(3)
        app.processEvents()
        cell = table.visualRect(table.model().index(5, table.COL_TEXT)).center()
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=cell)
        app.processEvents()
        QTest.mouseClick(table.btn_jump_latest, Qt.MouseButton.LeftButton)
        app.processEvents()
        assert sb.value() == sb.maximum()
        for i in range(61, 70):
            table.add_entry(SubtitleEntry(i + 1, i * 1000, i * 1000 + 800, f"Dòng {i + 1}", 0.95), auto_scroll=True)
            app.processEvents()
            assert sb.value() == sb.maximum(), f"Stopped following after real click at row {i + 1}"
    finally:
        table.close()


def test_empty_video_canvas_click_triggers_open_video() -> None:
    """Clicking the centered upload dropzone on an empty VideoCanvasWidget emits openVideoRequested."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from vsf_ui.video_canvas import VideoCanvasWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None

    canvas = VideoCanvasWidget()
    canvas.resize(640, 360)
    triggered: list[bool] = []
    canvas.openVideoRequested.connect(lambda: triggered.append(True))

    center = QPointF(320.0, 180.0)
    ev = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        center,
        center,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(ev)
    assert len(triggered) == 1

    # Once a video frame is loaded, clicking the canvas must NOT reopen the file dialog
    canvas.set_frame_bgr(np.zeros((180, 320, 3), dtype=np.uint8))
    canvas.mousePressEvent(ev)
    assert len(triggered) == 1
    canvas.close()



"""Regression tests: tolerant SRT import, undo-safe import, and never destroying a running scan thread."""

from __future__ import annotations

import os
from pathlib import Path
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from vsf_core.detector import VideoMetadata
from vsf_core.exporter import format_srt, parse_srt
from vsf_core.models import SubtitleEntry, ms_to_srt_timestamp, srt_timestamp_to_ms
import vsf_ui.main_window as mw_mod
from vsf_ui.main_window import MainWindow


def test_parse_srt_skips_bad_cue_and_ignores_position_tags() -> None:
    content = (
        "1\n00:00:01,000 --> 00:00:02,000\nMột\n\n"
        "2\n00:00:03,000 --> 00:00:04,000 X1:10 X2:200 Y1:5 Y2:50\nHai\n\n"
        "3\nnot-a-time --> also-bad\nRác\n\n"
        "4\n00:00:05.5 --> 00:00:06.250\nBốn\n"
    )
    entries = parse_srt(content)
    assert [e.text for e in entries] == ["Một", "Hai", "Bốn"]
    assert (entries[1].start_ms, entries[1].end_ms) == (3000, 4000)
    assert (entries[2].start_ms, entries[2].end_ms) == (5500, 6250)


def test_srt_roundtrip_beyond_99_hours() -> None:
    ms = 100 * 3_600_000 + 1_234
    assert srt_timestamp_to_ms(ms_to_srt_timestamp(ms)) == ms
    entries = parse_srt(format_srt([SubtitleEntry(1, ms, ms + 900, "Dài")]))
    assert len(entries) == 1 and entries[0].start_ms == ms


def test_import_srt_asks_and_keeps_undo_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None
    srt = tmp_path / "new.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nCâu mới\n", encoding="utf-8")
    monkeypatch.setattr(mw_mod.QFileDialog, "getOpenFileName", lambda *a, **k: (str(srt), ""))

    win = MainWindow()
    try:
        win.sub_table.replace_entries([SubtitleEntry(1, 0, 900, "Câu cũ A"), SubtitleEntry(2, 1000, 1900, "Câu cũ B")])

        # User says No -> table untouched
        monkeypatch.setattr(mw_mod.QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
        win.on_import_srt()
        assert [e.text for e in win.sub_table.get_entries()] == ["Câu cũ A", "Câu cũ B"]

        # User says Yes -> replaced, and Undo brings the old table back
        monkeypatch.setattr(mw_mod.QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
        win.on_import_srt()
        assert [e.text for e in win.sub_table.get_entries()] == ["Câu mới"]
        assert win.btn_undo.isEnabled()
        win.on_undo_table()
        assert [e.text for e in win.sub_table.get_entries()] == ["Câu cũ A", "Câu cũ B"]
    finally:
        win.close()
        win.deleteLater()


class _StubbornWorker(QThread):
    """Simulates a scan stuck in a long uninterruptible step (e.g. first-time model download)."""

    scanCompleted = Signal(int, float, bool)

    def __init__(self, release: threading.Event, parent=None) -> None:
        super().__init__(parent)
        self._release = release
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        self._release.wait(10)
        self.scanCompleted.emit(0, 0.0, True)


def test_close_never_destroys_running_scan_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    release = threading.Event()
    worker = _StubbornWorker(release, win)
    worker.scanCompleted.connect(win._on_worker_completed)
    win._worker = worker  # type: ignore[assignment]
    worker.start()

    real_wait = QThread.wait
    monkeypatch.setattr(_StubbornWorker, "wait", lambda self, ms=0: real_wait(self, min(int(ms), 50)))
    try:
        ev = QCloseEvent()
        win.closeEvent(ev)
        assert not ev.isAccepted()  # window stays open while the thread still runs
        assert worker.isRunning()

        release.set()
        assert real_wait(worker, 5000)
        for _ in range(50):
            app.processEvents()
        assert win._worker is None  # cleaned up, close was re-triggered safely
        ev2 = QCloseEvent()
        win.closeEvent(ev2)
        assert ev2.isAccepted()
    finally:
        release.set()
        win.deleteLater()


def test_close_asks_before_losing_unexported_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    _app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        win.sub_table.replace_entries([SubtitleEntry(1, 1000, 2000, "Chưa xuất")])
        asked: list[int] = []

        def _answer_no(*_a, **_k):
            asked.append(1)
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(mw_mod.QMessageBox, "question", _answer_no)
        ev = QCloseEvent()
        win.closeEvent(ev)
        assert asked and not ev.isAccepted()  # user said No -> table kept

        win._exported_rows = win._table_signature()  # same rows as last export -> no question
        asked.clear()
        ev2 = QCloseEvent()
        win.closeEvent(ev2)
        assert not asked and ev2.isAccepted()
    finally:
        win.deleteLater()


def test_original_rules_are_preselected_for_vietnamese_only() -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = MainWindow()
    try:
        assert win.combo_lang.currentData() == "vi" and win.chk_original_rules.isChecked()
        win.combo_lang.setCurrentIndex(win.combo_lang.findData("latin"))
        assert not win.chk_original_rules.isChecked()
        win.chk_original_rules.setChecked(True)  # the user may still choose it
        assert win.chk_original_rules.isChecked()
        win.combo_lang.setCurrentIndex(win.combo_lang.findData("vi"))
        assert win.chk_original_rules.isChecked()
    finally:
        win.close()


def test_original_rules_checkbox_selects_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = MainWindow()
    try:
        configs = []
        monkeypatch.setattr(mw_mod, "ExtractionWorker", lambda path, cfg, *a, **k: configs.append(cfg))
        monkeypatch.setattr(win, "_start_worker", lambda worker: None)
        win._video_meta = VideoMetadata(str(tmp_path / "film.mp4"), 1920, 1080, 25.0, 100, 4000)
        win.on_start_scan()  # Vietnamese is preselected: the rules of the original are the default
        assert not win.spin_sample_fps.isEnabled()
        win.chk_original_rules.setChecked(False)
        assert win.spin_sample_fps.isEnabled() and not win.chk_any_alignment.isEnabled()
        win.on_start_scan()
        assert [c.detector for c in configs] == ["original", "default"]

        win.chk_original_rules.setChecked(True)
        win.chk_any_alignment.setChecked(True)
        win.on_start_scan()
        assert [c.text_alignment for c in configs] == ["center", "center", "any"]
    finally:
        win.close()


def test_sharing_the_computer_is_a_choice_in_the_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None
    win = MainWindow()
    try:
        configs = []
        monkeypatch.setattr(mw_mod, "ExtractionWorker", lambda path, cfg, *a, **k: configs.append(cfg))
        monkeypatch.setattr(win, "_start_worker", lambda worker: None)
        win._video_meta = VideoMetadata(str(tmp_path / "film.mp4"), 1920, 1080, 25.0, 100, 4000)
        win.on_start_scan()
        win.chk_share_cpu.setChecked(True)
        win.on_start_scan()
        assert [c.share_cpu for c in configs] == [False, True]
        assert "CPU" in win.chk_use_gpu.toolTip()  # says which part of the work the graphics card takes
    finally:
        win.close()

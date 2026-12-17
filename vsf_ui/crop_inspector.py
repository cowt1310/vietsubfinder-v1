"""Live bottom QC bar showing the original RGB cropped subtitle image right above a quick editor."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent, QPixmap, QResizeEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vsf_core.models import SubtitleEntry, ms_to_display_time


class _QuickSubtitleEdit(QPlainTextEdit):
    """Compact subtitle text box where Enter saves & jumps next, Shift+Enter inserts newline."""

    commitAndNext = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
            else:
                event.accept()
                self.commitAndNext.emit()
            return
        super().keyPressEvent(event)


class CropInspectorWidget(QFrame):
    """Displays the cropped RGB image corresponding to the selected subtitle row for rapid QC."""

    textChangedForRow = Signal(int, str)
    navigateRequested = Signal(int)  # -1 = previous, +1 = next
    deleteRowRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._current_row: int = -1
        self._total_rows: int = 0
        self._raw_pixmap: QPixmap | None = None
        self._blocking_edit: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        # Header row: metadata + prev/next/delete controls
        hdr = QHBoxLayout()
        hdr.setSpacing(6)

        self.lbl_meta = QLabel("🔍 Đối chiếu ảnh gốc — Chọn một dòng phụ đề ở bảng trên để kiểm tra")
        self.lbl_meta.setObjectName("MutedLabel")

        self.btn_prev = QPushButton("◀ Trước")
        self.btn_prev.setFixedHeight(26)
        self.btn_prev.setEnabled(False)
        self.btn_prev.clicked.connect(lambda: self.navigateRequested.emit(-1))

        self.btn_next = QPushButton("Tiếp ▶")
        self.btn_next.setFixedHeight(26)
        self.btn_next.setEnabled(False)
        self.btn_next.clicked.connect(lambda: self.navigateRequested.emit(1))

        self.btn_del = QPushButton("🗑")
        self.btn_del.setFixedSize(34, 28)
        self.btn_del.setStyleSheet("padding: 0px; font-size: 13px;")
        self.btn_del.setToolTip("Xóa dòng phụ đề đang đối chiếu")
        self.btn_del.setEnabled(False)
        self.btn_del.clicked.connect(self._on_delete_clicked)

        hdr.addWidget(self.lbl_meta, 1)
        hdr.addWidget(self.btn_prev)
        hdr.addWidget(self.btn_next)
        hdr.addWidget(self.btn_del)
        root.addLayout(hdr)

        # Original RGB crop preview strip
        self.lbl_image = QLabel("Chưa chọn dòng nào")
        self.lbl_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_image.setMinimumHeight(54)
        self.lbl_image.setMaximumHeight(74)
        self.lbl_image.setStyleSheet(
            "background-color: #0b0e14; border: 1px solid #252a3a; border-radius: 6px; color: #64748b;"
        )
        root.addWidget(self.lbl_image)

        # Quick text edit synced live with the subtitle table
        self.txt_edit = _QuickSubtitleEdit()
        self.txt_edit.setFixedHeight(42)
        self.txt_edit.setPlaceholderText(
            "Sửa nhanh nội dung phụ đề khớp với ảnh trên (Enter: nhảy câu tiếp theo | Shift+Enter: xuống dòng)..."
        )
        self.txt_edit.setStyleSheet("font-size: 14px; font-weight: 500; padding: 4px 8px;")
        self.txt_edit.setEnabled(False)
        self.txt_edit.textChanged.connect(self._on_text_changed)
        self.txt_edit.commitAndNext.connect(lambda: self.navigateRequested.emit(1))
        root.addWidget(self.txt_edit)

    def clear_selection(self) -> None:
        self._current_row = -1
        self._total_rows = 0
        self._raw_pixmap = None
        self.lbl_meta.setText("🔍 Đối chiếu ảnh gốc — Chọn một dòng phụ đề ở bảng trên để kiểm tra")
        self.lbl_image.setPixmap(QPixmap())
        self.lbl_image.setText("Chưa chọn dòng nào")
        self._blocking_edit = True
        self.txt_edit.setPlainText("")
        self._blocking_edit = False
        for w in (self.txt_edit, self.btn_prev, self.btn_next, self.btn_del):
            w.setEnabled(False)

    def show_entry(self, row: int, total_rows: int, entry: SubtitleEntry | None) -> None:
        """Display the selected row's original RGB crop and text for instant side-by-side QC."""
        if entry is None or row < 0:
            self.clear_selection()
            return

        self._current_row = row
        self._total_rows = total_rows

        self.lbl_meta.setText(
            f"🔍 Đối chiếu ảnh — Dòng #{row + 1}/{total_rows}  |  "
            f"{ms_to_display_time(entry.start_ms)} ➔ {ms_to_display_time(entry.end_ms)}  |  "
            f"Tự tin OCR: {entry.confidence:.0%}"
        )

        self.btn_prev.setEnabled(row > 0)
        self.btn_next.setEnabled(row + 1 < total_rows)
        self.btn_del.setEnabled(True)
        self.txt_edit.setEnabled(True)

        if entry.crop_jpeg:
            pix = QPixmap()
            if pix.loadFromData(entry.crop_jpeg, "JPG"):
                self._raw_pixmap = pix
                self._render_scaled_pixmap()
            else:
                self._raw_pixmap = None
                self.lbl_image.setPixmap(QPixmap())
                self.lbl_image.setText("Không đọc được ảnh cắt của dòng này")
        else:
            self._raw_pixmap = None
            self.lbl_image.setPixmap(QPixmap())
            self.lbl_image.setText("Chưa có ảnh chụp cho dòng này (hãy mở kèm file Video gốc hoặc quét lại)")

        if self.txt_edit.toPlainText() != entry.text:
            self._blocking_edit = True
            self.txt_edit.setPlainText(entry.text)
            self._blocking_edit = False

    def _render_scaled_pixmap(self) -> None:
        if self._raw_pixmap is None or self._raw_pixmap.isNull():
            return
        avail_w = max(120, self.lbl_image.width() - 8)
        avail_h = max(44, self.lbl_image.height() - 6)
        scaled = self._raw_pixmap.scaled(
            avail_w,
            avail_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_image.setText("")
        self.lbl_image.setPixmap(scaled)

    def _on_text_changed(self) -> None:
        if self._blocking_edit or self._current_row < 0:
            return
        self.textChangedForRow.emit(self._current_row, self.txt_edit.toPlainText())

    def _on_delete_clicked(self) -> None:
        if self._current_row >= 0:
            self.deleteRowRequested.emit(self._current_row)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._render_scaled_pixmap()


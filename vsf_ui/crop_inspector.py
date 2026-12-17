"""Live bottom QC bar showing the original RGB cropped subtitle image right above a quick editor."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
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
from vsf_ui.icons import get_icon, render_svg_pixmap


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
        self.setObjectName("SubCard")
        self._current_row: int = -1
        self._total_rows: int = 0
        self._raw_pixmap: QPixmap | None = None
        self._blocking_edit: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header row: crisp vector eye icon + metadata + prev/next/delete icon buttons
        hdr = QHBoxLayout()
        hdr.setSpacing(6)

        lbl_icon = QLabel()
        lbl_icon.setPixmap(render_svg_pixmap("eye", "#818CF8", 15, stroke_width=2.0))
        lbl_icon.setFixedSize(16, 16)

        self.lbl_meta = QLabel("Đối chiếu ảnh gốc — Chọn một dòng phụ đề ở bảng trên")
        self.lbl_meta.setObjectName("MutedLabel")

        self.btn_prev = QPushButton()
        self.btn_prev.setObjectName("IconBtn")
        self.btn_prev.setIcon(get_icon("chevron_left", "#E4E4E7", 15))
        self.btn_prev.setIconSize(QSize(15, 15))
        self.btn_prev.setFixedSize(32, 32)
        self.btn_prev.setToolTip("Câu trước")
        self.btn_prev.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_prev.setEnabled(False)
        self.btn_prev.clicked.connect(lambda: self.navigateRequested.emit(-1))

        self.btn_next = QPushButton()
        self.btn_next.setObjectName("IconBtn")
        self.btn_next.setIcon(get_icon("chevron_right", "#E4E4E7", 15))
        self.btn_next.setIconSize(QSize(15, 15))
        self.btn_next.setFixedSize(32, 32)
        self.btn_next.setToolTip("Câu tiếp theo")
        self.btn_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_next.setEnabled(False)
        self.btn_next.clicked.connect(lambda: self.navigateRequested.emit(1))

        self.btn_del = QPushButton()
        self.btn_del.setObjectName("IconDangerBtn")
        self.btn_del.setIcon(get_icon("trash", "#FCA5A5", 15))
        self.btn_del.setIconSize(QSize(15, 15))
        self.btn_del.setFixedSize(32, 32)
        self.btn_del.setToolTip("Xóa dòng phụ đề đang đối chiếu")
        self.btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_del.setEnabled(False)
        self.btn_del.clicked.connect(self._on_delete_clicked)

        hdr.addWidget(lbl_icon)
        hdr.addWidget(self.lbl_meta, 1)
        hdr.addWidget(self.btn_prev)
        hdr.addWidget(self.btn_next)
        hdr.addWidget(self.btn_del)
        root.addLayout(hdr)

        # Original RGB crop preview strip (cinema dark frame)
        self.lbl_image = QLabel("Chưa chọn dòng phụ đề")
        self.lbl_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_image.setMinimumHeight(56)
        self.lbl_image.setMaximumHeight(76)
        self.lbl_image.setStyleSheet(
            "background-color: #07080C; border: 1px solid #232634; border-radius: 7px; "
            "color: #52525B; font-size: 12px;"
        )
        root.addWidget(self.lbl_image)

        # Quick text edit synced live with the subtitle table
        self.txt_edit = _QuickSubtitleEdit()
        self.txt_edit.setFixedHeight(44)
        self.txt_edit.setPlaceholderText(
            "Sửa nhanh nội dung khớp với ảnh trên (Enter: câu tiếp  •  Shift+Enter: xuống dòng)"
        )
        self.txt_edit.setStyleSheet("font-size: 14px; font-weight: 500; padding: 5px 10px;")
        self.txt_edit.setEnabled(False)
        self.txt_edit.textChanged.connect(self._on_text_changed)
        self.txt_edit.commitAndNext.connect(lambda: self.navigateRequested.emit(1))
        root.addWidget(self.txt_edit)

    def clear_selection(self) -> None:
        self._current_row = -1
        self._total_rows = 0
        self._raw_pixmap = None
        self.lbl_meta.setText("Đối chiếu ảnh gốc — Chọn một dòng phụ đề ở bảng trên")
        self.lbl_image.setPixmap(QPixmap())
        self.lbl_image.setText("Chưa chọn dòng phụ đề")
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
            f"Đối chiếu ảnh  •  Dòng #{row + 1}/{total_rows}  •  "
            f"{ms_to_display_time(entry.start_ms)} → {ms_to_display_time(entry.end_ms)}  •  "
            f"OCR {entry.confidence:.0%}"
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
        avail_h = max(46, self.lbl_image.height() - 6)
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

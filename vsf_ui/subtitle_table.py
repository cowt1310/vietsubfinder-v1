"""Live interactive subtitle table widget supporting click-to-seek and inline text editing."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from vsf_core.models import SubtitleEntry, ms_to_display_time, srt_timestamp_to_ms


class SubtitleTableWidget(QTableWidget):
    """Displays extracted subtitle rows with inline editing and timestamp click-to-seek."""

    seekRequested = Signal(int)  # Emits target_ms
    countChanged = Signal(int)
    rowSelected = Signal(int)  # Emits currently selected row index (-1 if none)

    COL_INDEX = 0
    COL_START = 1
    COL_END = 2
    COL_TEXT = 3

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, 4, parent)
        self.setHorizontalHeaderLabels(["#", "Bắt đầu", "Kết thúc", "Nội dung phụ đề (Nhấp đúp để sửa)"])
        self.verticalHeader().setVisible(False)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

        header = self.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionResizeMode(self.COL_INDEX, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(self.COL_START, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(self.COL_END, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(self.COL_TEXT, QHeaderView.ResizeMode.Stretch)

        self.setColumnWidth(self.COL_INDEX, 48)
        self.setColumnWidth(self.COL_START, 114)
        self.setColumnWidth(self.COL_END, 114)

        self._mono_font = QFont("Cascadia Mono", 9)
        self._mono_font.setStyleHint(QFont.StyleHint.Monospace)
        self._idx_brush = QBrush(QColor("#71717A"))
        self._low_conf_brush = QBrush(QColor("#FBBF24"))
        self._time_brush = QBrush(QColor("#A1A1AA"))

        self._updating_programmatically = False
        self._sticky_scroll = True
        self.cellClicked.connect(self._on_cell_clicked)
        self.currentCellChanged.connect(self._on_current_cell_changed)
        self.verticalScrollBar().valueChanged.connect(self._on_vscroll_changed)

    def _on_vscroll_changed(self, value: int) -> None:
        if self._updating_programmatically:
            return
        sb = self.verticalScrollBar()
        self._sticky_scroll = (sb.maximum() == 0) or (value >= sb.maximum())

    def clear_entries(self) -> None:
        self._sticky_scroll = True
        self.setRowCount(0)
        self.countChanged.emit(0)
        self.rowSelected.emit(-1)

    def replace_entries(self, entries: list[SubtitleEntry]) -> None:
        """Replace all rows efficiently in one batch with a single countChanged signal."""
        self._updating_programmatically = True
        try:
            self.setRowCount(0)
            for row_idx, entry in enumerate(entries):
                self.insertRow(row_idx)
                self._populate_row(row_idx, entry)
        finally:
            self._updating_programmatically = False
        self.countChanged.emit(self.rowCount())
        if self.rowCount() > 0:
            self.selectRow(0)
            self.rowSelected.emit(0)
        else:
            self.rowSelected.emit(-1)

    def add_entry(self, entry: SubtitleEntry, auto_scroll: bool = True) -> None:
        sb = self.verticalScrollBar()
        was_at_bottom = (sb.maximum() == 0) or (sb.value() >= sb.maximum())
        should_scroll = auto_scroll and self._sticky_scroll and was_at_bottom
        self._updating_programmatically = True
        try:
            row = self.rowCount()
            self.insertRow(row)
            self._populate_row(row, entry)
            if should_scroll:
                self.scrollToBottom()
        finally:
            self._updating_programmatically = False
        self.countChanged.emit(self.rowCount())

    def update_last_entry(self, entry: SubtitleEntry) -> None:
        if self.rowCount() == 0:
            self.add_entry(entry)
            return
        self._updating_programmatically = True
        try:
            row = self.rowCount() - 1
            self._populate_row(row, entry)
        finally:
            self._updating_programmatically = False

    def _populate_row(self, row: int, entry: SubtitleEntry) -> None:
        idx_item = QTableWidgetItem(str(row + 1))
        idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        idx_item.setFont(self._mono_font)
        idx_item.setForeground(self._low_conf_brush if entry.confidence < 0.72 else self._idx_brush)
        idx_item.setData(Qt.ItemDataRole.UserRole, float(entry.confidence))
        idx_item.setData(Qt.ItemDataRole.UserRole + 1, entry.crop_jpeg)

        start_item = QTableWidgetItem(ms_to_display_time(entry.start_ms))
        start_item.setData(Qt.ItemDataRole.UserRole, entry.start_ms)
        start_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        start_item.setFont(self._mono_font)
        start_item.setForeground(self._time_brush)

        end_item = QTableWidgetItem(ms_to_display_time(entry.end_ms))
        end_item.setData(Qt.ItemDataRole.UserRole, entry.end_ms)
        end_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        end_item.setFont(self._mono_font)
        end_item.setForeground(self._time_brush)

        text_item = QTableWidgetItem(entry.text)
        cam_note = " | Đã giữ ảnh màu gốc trong RAM" if entry.crop_jpeg else ""
        text_item.setToolTip(f"Độ tự tin OCR: {entry.confidence:.0%}{cam_note}")

        self.setItem(row, self.COL_INDEX, idx_item)
        self.setItem(row, self.COL_START, start_item)
        self.setItem(row, self.COL_END, end_item)
        self.setItem(row, self.COL_TEXT, text_item)
        line_cnt = max(1, entry.text.count("\n") + 1)
        self.setRowHeight(row, 32 if line_cnt == 1 else min(76, 22 * line_cnt + 14))

    def delete_selected_rows(self) -> None:
        selected_rows = sorted({idx.row() for idx in self.selectedIndexes()}, reverse=True)
        if not selected_rows:
            return
        for row in selected_rows:
            self.removeRow(row)
        self._reindex_rows()
        self.countChanged.emit(self.rowCount())
        self.rowSelected.emit(self.currentRow())

    def insert_blank_row(self, at_ms: int = 0) -> None:
        entry = SubtitleEntry(
            index=self.rowCount() + 1,
            start_ms=max(0, at_ms),
            end_ms=max(0, at_ms) + 2000,
            text="Nhập phụ đề...",
            confidence=1.0,
        )
        self.add_entry(entry, auto_scroll=False)
        last_row = self.rowCount() - 1
        self.scrollToBottom()
        self.selectRow(last_row)
        self.editItem(self.item(last_row, self.COL_TEXT))

    def filter_rows(self, keyword: str) -> None:
        kw = keyword.strip().lower()
        for row in range(self.rowCount()):
            txt_item = self.item(row, self.COL_TEXT)
            txt = txt_item.text().lower() if txt_item else ""
            self.setRowHidden(row, bool(kw) and kw not in txt)

    def _reindex_rows(self) -> None:
        self._updating_programmatically = True
        try:
            for row in range(self.rowCount()):
                item = self.item(row, self.COL_INDEX)
                if item is not None:
                    item.setText(str(row + 1))
        finally:
            self._updating_programmatically = False

    def _parse_cell_ms(self, row: int, col: int, fallback_ms: int) -> int:
        item = self.item(row, col)
        if item is None:
            return fallback_ms
        try:
            return srt_timestamp_to_ms(item.text())
        except ValueError:
            stored = item.data(Qt.ItemDataRole.UserRole)
            return int(stored) if isinstance(stored, int) else fallback_ms

    def _on_cell_clicked(self, row: int, _col: int) -> None:
        # Pause live auto-scroll when the user clicks a row to inspect/check it during a scan
        self._sticky_scroll = False
        start_ms = self._parse_cell_ms(row, self.COL_START, 0)
        end_ms = self._parse_cell_ms(row, self.COL_END, start_ms)
        mid_ms = (start_ms + max(start_ms, end_ms)) // 2
        self.seekRequested.emit(mid_ms)

    def _on_current_cell_changed(self, current_row: int, _curr_col: int, _prev_row: int, _prev_col: int) -> None:
        if self._updating_programmatically:
            return
        self.rowSelected.emit(current_row)
        if current_row >= 0:
            start_ms = self._parse_cell_ms(current_row, self.COL_START, 0)
            end_ms = self._parse_cell_ms(current_row, self.COL_END, start_ms)
            mid_ms = (start_ms + max(start_ms, end_ms)) // 2
            self.seekRequested.emit(mid_ms)

    def get_entry_at(self, row: int) -> SubtitleEntry | None:
        """Return the SubtitleEntry at `row` (including cached confidence and crop_jpeg)."""
        if row < 0 or row >= self.rowCount():
            return None
        text_item = self.item(row, self.COL_TEXT)
        txt = text_item.text().strip() if text_item else ""
        start_ms = self._parse_cell_ms(row, self.COL_START, 0)
        end_ms = self._parse_cell_ms(row, self.COL_END, start_ms + 1500)
        if end_ms <= start_ms:
            end_ms = start_ms + 500
        idx_item = self.item(row, self.COL_INDEX)
        conf_val = idx_item.data(Qt.ItemDataRole.UserRole) if idx_item else None
        crop_val = idx_item.data(Qt.ItemDataRole.UserRole + 1) if idx_item else None
        confidence = float(conf_val) if isinstance(conf_val, (int, float)) else 1.0
        crop_jpeg = bytes(crop_val) if isinstance(crop_val, (bytes, bytearray)) else None
        return SubtitleEntry(
            index=row + 1,
            start_ms=start_ms,
            end_ms=end_ms,
            text=txt,
            confidence=confidence,
            crop_jpeg=crop_jpeg,
        )

    def update_row_text(self, row: int, new_text: str) -> None:
        """Update text cell for `row` cleanly from external QC inspector."""
        if row < 0 or row >= self.rowCount():
            return
        item = self.item(row, self.COL_TEXT)
        if item is not None and item.text() != new_text:
            self._updating_programmatically = True
            try:
                item.setText(new_text)
            finally:
                self._updating_programmatically = False

    def set_row_crop_jpeg(self, row: int, crop_jpeg: bytes) -> None:
        """Attach an extracted JPEG crop to `row` so future QC checks are instant."""
        if row < 0 or row >= self.rowCount():
            return
        idx_item = self.item(row, self.COL_INDEX)
        if idx_item is not None:
            idx_item.setData(Qt.ItemDataRole.UserRole + 1, crop_jpeg)

    def select_next_visible_row(self, start_row: int, step: int = 1) -> int:
        """Move selection to the next/previous non-hidden row and return its index."""
        total = self.rowCount()
        if total == 0:
            return -1
        r = start_row + step
        while 0 <= r < total:
            if not self.isRowHidden(r):
                self.setCurrentCell(r, self.COL_TEXT)
                self.selectRow(r)
                return r
            r += step
        return -1

    def get_entries(self) -> list[SubtitleEntry]:
        """Collect all rows (including user inline edits) as SubtitleEntry objects."""
        entries: list[SubtitleEntry] = []
        for row in range(self.rowCount()):
            text_item = self.item(row, self.COL_TEXT)
            txt = text_item.text().strip() if text_item else ""
            if not txt:
                continue
            start_ms = self._parse_cell_ms(row, self.COL_START, 0)
            end_ms = self._parse_cell_ms(row, self.COL_END, start_ms + 1500)
            if end_ms <= start_ms:
                end_ms = start_ms + 500
            idx_item = self.item(row, self.COL_INDEX)
            conf_val = idx_item.data(Qt.ItemDataRole.UserRole) if idx_item else None
            crop_val = idx_item.data(Qt.ItemDataRole.UserRole + 1) if idx_item else None
            confidence = float(conf_val) if isinstance(conf_val, (int, float)) else 1.0
            crop_jpeg = crop_val if isinstance(crop_val, (bytes, bytearray)) else None
            entries.append(
                SubtitleEntry(
                    index=len(entries) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=txt,
                    confidence=confidence,
                    crop_jpeg=bytes(crop_jpeg) if crop_jpeg is not None else None,
                )
            )
        return entries


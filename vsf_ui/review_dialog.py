"""Full visual subtitle QC dialog showing every subtitle side-by-side with its cropped RGB image."""

from __future__ import annotations

import base64
import html
from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vsf_core.models import ROIBox, SubtitleEntry, ms_to_display_time
from vsf_core.vision_cleaner import extract_missing_crops_from_video, is_suspect_for_vision
from vsf_ui.icons import get_icon, render_svg_pixmap


def export_visual_qc_html(
    entries: list[SubtitleEntry],
    output_path: str | Path,
    title: str = "Báo cáo Đối chiếu Ảnh & Phụ đề",
) -> Path:
    """Export a self-contained Cinema Carbon HTML visual QC sheet with embedded JPEG crops."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows_html: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        ts = f"{ms_to_display_time(entry.start_ms)} &rarr; {ms_to_display_time(entry.end_ms)}"
        safe_text = html.escape(entry.text).replace("\n", "<br>")
        if entry.crop_jpeg:
            b64 = base64.b64encode(entry.crop_jpeg).decode("ascii")
            img_html = f'<img src="data:image/jpeg;base64,{b64}" alt="Sub #{idx}" />'
        else:
            img_html = '<span class="muted">Không có ảnh cắt</span>'

        suspect_cls = " suspect" if is_suspect_for_vision(entry) else ""
        rows_html.append(
            f'<tr class="{suspect_cls.strip()}">'
            f'<td class="col-idx"><strong>#{idx}</strong><div class="ts">{ts}</div>'
            f'<div class="conf">OCR {entry.confidence:.0%}</div></td>'
            f'<td class="col-img">{img_html}</td>'
            f'<td class="col-txt">{safe_text}</td>'
            f"</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
  body {{ background:#09090B; color:#F4F4F5; font-family:"Segoe UI",system-ui,sans-serif; margin:24px; }}
  .hdr {{ display:flex; align-items:center; gap:10px; margin-bottom:6px; }}
  .badge {{ background:#1E1B4B; color:#A5B4FC; border:1px solid #3730A3; border-radius:6px; padding:2px 8px; font-size:11px; font-weight:700; letter-spacing:0.6px; }}
  h1 {{ font-size:20px; margin:0; color:#FAFAFA; }}
  .meta {{ color:#A1A1AA; font-size:13px; margin-bottom:18px; }}
  table {{ width:100%; border-collapse:collapse; background:#111217; border:1px solid #1F212D; border-radius:10px; overflow:hidden; }}
  th {{ background:#14161E; color:#A1A1AA; text-align:left; padding:10px 14px; font-size:12px; text-transform:uppercase; letter-spacing:0.4px; border-bottom:1px solid #252838; }}
  td {{ padding:10px 14px; border-bottom:1px solid #1C1E2A; vertical-align:middle; }}
  tr.suspect {{ background:#1B1825; }}
  .col-idx {{ width:155px; white-space:nowrap; font-size:13px; font-family:"Cascadia Mono",Consolas,monospace; }}
  .ts {{ color:#A1A1AA; font-size:11px; margin-top:3px; }}
  .conf {{ color:#38BDF8; font-size:11px; margin-top:2px; }}
  .col-img {{ width:48%; text-align:center; background:#07080C; }}
  .col-img img {{ max-width:100%; max-height:76px; border-radius:5px; display:block; margin:0 auto; }}
  .col-txt {{ font-size:15px; line-height:1.45; color:#F4F4F5; }}
  .muted {{ color:#52525B; font-size:12px; }}
</style>
</head>
<body>
  <div class="hdr"><span class="badge">VISUAL QC</span><h1>{html.escape(title)}</h1></div>
  <div class="meta">Tổng số phụ đề: <strong>{len(entries)}</strong> dòng (các dòng tô nền nhẹ là dòng nghi ngờ / độ tự tin OCR thấp).</div>
  <table>
    <thead><tr><th># / Thời gian</th><th>Ảnh màu gốc đã chụp</th><th>Phụ đề đã xuất</th></tr></thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")
    return path


class _ReviewCellEdit(QPlainTextEdit):
    """Per-row subtitle editor where Enter commits & focuses the next visible row."""

    nextRowRequested = Signal(int)

    def __init__(self, row_idx: int, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.row_idx = row_idx
        self.setPlainText(text)
        self.setFixedHeight(62)
        self.setStyleSheet(
            "QPlainTextEdit { background:#15171F; color:#F4F4F5; border:1px solid #282B3A; "
            "border-radius:7px; padding:6px 10px; font-size:14px; }"
            "QPlainTextEdit:focus { border:1.5px solid #38BDF8; background:#191C26; }"
        )

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
            else:
                event.accept()
                self.nextRowRequested.emit(self.row_idx)
            return
        super().keyPressEvent(event)


class SubtitleReviewDialog(QDialog):
    """Scrollable visual QC studio displaying each subtitle alongside its original RGB crop."""

    def __init__(
        self,
        entries: list[SubtitleEntry],
        video_path: str | None = None,
        roi: ROIBox | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Đối Chiếu Ảnh Gốc & Kiểm Tra Phụ Đề")
        self.resize(1220, 800)
        self.setMinimumSize(980, 640)
        self.setModal(True)

        # Work on shallow copies so Cancel leaves original entries completely untouched
        self._entries: list[SubtitleEntry] = [
            SubtitleEntry(e.index, e.start_ms, e.end_ms, e.text, e.confidence, e.crop_jpeg) for e in entries
        ]
        self._orig_texts: list[str] = [e.text for e in self._entries]
        self._deleted_flags: list[bool] = [False] * len(self._entries)
        self._suspect_flags: list[bool] = [is_suspect_for_vision(e) for e in self._entries]
        self._editors: list[_ReviewCellEdit] = []
        self._del_buttons: list[QPushButton] = []
        self._video_path = video_path
        self._roi = roi
        self._result_entries: list[SubtitleEntry] | None = None

        self._mono_font = QFont("Cascadia Mono", 9)
        self._mono_font.setStyleHint(QFont.StyleHint.Monospace)

        # Auto-extract missing crops from open video (for imported .SRT workflow)
        if self._video_path and self._roi is not None:
            if any(e.crop_jpeg is None for e in self._entries):
                extract_missing_crops_from_video(self._entries, self._video_path, self._roi)

        self._build_ui()
        self._populate_rows()
        self._update_summary()

    @property
    def reviewed_entries(self) -> list[SubtitleEntry]:
        if self._result_entries is not None:
            return self._result_entries
        return self._collect_current_entries()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Top stats + filters card
        top_card = QFrame()
        top_card.setObjectName("Card")
        top_layout = QHBoxLayout(top_card)
        top_layout.setContentsMargins(14, 10, 14, 10)
        top_layout.setSpacing(10)

        lbl_ic = QLabel()
        lbl_ic.setPixmap(render_svg_pixmap("eye", "#818CF8", 16, stroke_width=2.0))
        lbl_ic.setFixedSize(18, 18)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setObjectName("SectionTitle")

        self.combo_filter = QComboBox()
        self.combo_filter.addItem("Tất cả các dòng", "all")
        self.combo_filter.addItem("Chỉ câu nghi ngờ / mờ / dính chữ", "suspect")
        self.combo_filter.addItem("Chỉ dòng đã sửa / đánh dấu xóa", "modified")
        self.combo_filter.setMinimumWidth(245)
        self.combo_filter.currentIndexChanged.connect(self._apply_filters)

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Tìm chữ...")
        self.txt_search.setClearButtonEnabled(True)
        self.txt_search.addAction(
            get_icon("search", "#71717A", 14),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self.txt_search.setMaximumWidth(200)
        self.txt_search.textChanged.connect(self._apply_filters)

        self.btn_export_html = QPushButton(" Xuất HTML đối chiếu")
        self.btn_export_html.setIcon(get_icon("globe", "#38BDF8", 15))
        self.btn_export_html.setIconSize(QSize(15, 15))
        self.btn_export_html.setToolTip("Xuất file .HTML chứa ảnh gốc song song từng câu phụ đề để mở bằng trình duyệt")
        self.btn_export_html.clicked.connect(self.on_export_html)

        top_layout.addWidget(lbl_ic)
        top_layout.addWidget(self.lbl_summary, 1)
        top_layout.addWidget(self.combo_filter)
        top_layout.addWidget(self.txt_search)
        top_layout.addWidget(self.btn_export_html)
        root.addWidget(top_card)

        # Main review table
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["# / Thời gian", "Ảnh màu gốc đã chụp", "Nội dung phụ đề (Sửa trực tiếp — Enter nhảy câu tiếp)", "Xóa"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        hdr = self.table.horizontalHeader()
        hdr.setHighlightSections(False)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 138)
        self.table.setColumnWidth(1, 476)
        self.table.setColumnWidth(3, 58)
        root.addWidget(self.table, 1)

        # Bottom footer
        footer = QHBoxLayout()
        footer.setSpacing(10)

        lbl_tip_ic = QLabel()
        lbl_tip_ic.setPixmap(render_svg_pixmap("info", "#71717A", 14, stroke_width=1.9))
        lbl_tip_ic.setFixedSize(16, 16)

        lbl_tip = QLabel("Gõ sửa trực tiếp từng dòng đối chiếu với ảnh bên trái, nhấn Enter để nhảy xuống câu tiếp theo.")
        lbl_tip.setObjectName("MutedLabel")

        self.btn_cancel = QPushButton("Đóng")
        self.btn_cancel.setMinimumHeight(36)
        self.btn_cancel.clicked.connect(self.reject)

        self.btn_save = QPushButton(" Lưu thay đổi vào bảng chính")
        self.btn_save.setObjectName("StartBtn")
        self.btn_save.setIcon(get_icon("check", "#FFFFFF", 15, stroke_width=2.4))
        self.btn_save.setIconSize(QSize(15, 15))
        self.btn_save.setMinimumHeight(36)
        self.btn_save.clicked.connect(self._on_save)

        footer.addWidget(lbl_tip_ic)
        footer.addWidget(lbl_tip, 1)
        footer.addWidget(self.btn_cancel)
        footer.addWidget(self.btn_save)
        root.addLayout(footer)

        for w in (self.combo_filter, self.btn_export_html, self.btn_cancel, self.btn_save):
            w.setCursor(Qt.CursorShape.PointingHandCursor)

    def _populate_rows(self) -> None:
        self.table.setRowCount(len(self._entries))
        self._editors.clear()
        self._del_buttons.clear()

        for row_idx, entry in enumerate(self._entries):
            self.table.setRowHeight(row_idx, 78)

            # Column 0: Index + timestamp + OCR confidence (monospace)
            ts_text = (
                f"#{row_idx + 1}\n"
                f"{ms_to_display_time(entry.start_ms)}\n"
                f"→ {ms_to_display_time(entry.end_ms)}"
            )
            meta_item = QTableWidgetItem(ts_text)
            meta_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            meta_item.setFont(self._mono_font)
            if self._suspect_flags[row_idx]:
                meta_item.setForeground(QColor("#FBBF24"))
                meta_item.setToolTip(f"Câu nghi ngờ — Độ tự tin OCR: {entry.confidence:.0%}")
            else:
                meta_item.setForeground(QColor("#A1A1AA"))
                meta_item.setToolTip(f"Độ tự tin OCR: {entry.confidence:.0%}")
            self.table.setItem(row_idx, 0, meta_item)

            # Column 1: Cropped original RGB subtitle image
            img_lbl = QLabel()
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img_lbl.setStyleSheet(
                "background-color: #07080C; border: 1px solid #222636; border-radius: 6px; padding: 2px;"
            )
            if entry.crop_jpeg:
                pix = QPixmap()
                if pix.loadFromData(entry.crop_jpeg, "JPG"):
                    scaled = pix.scaled(
                        458,
                        66,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    img_lbl.setPixmap(scaled)
                else:
                    img_lbl.setText("Lỗi giải mã ảnh")
            else:
                img_lbl.setText("Chưa có ảnh gốc")
                img_lbl.setStyleSheet(
                    "background-color: #07080C; border: 1px solid #222636; "
                    "color: #52525B; border-radius: 6px; font-size: 12px;"
                )
            self.table.setCellWidget(row_idx, 1, img_lbl)

            # Column 2: Inline editable subtitle box
            editor = _ReviewCellEdit(row_idx, entry.text)
            editor.textChanged.connect(lambda r=row_idx: self._on_row_text_changed(r))
            editor.nextRowRequested.connect(self._focus_next_visible_row)
            self._editors.append(editor)
            self.table.setCellWidget(row_idx, 2, editor)

            # Column 3: Mark-for-delete toggle icon button
            btn_del = QPushButton()
            btn_del.setObjectName("IconDangerBtn")
            btn_del.setIcon(get_icon("trash", "#FCA5A5", 15))
            btn_del.setIconSize(QSize(15, 15))
            btn_del.setCheckable(True)
            btn_del.setFixedSize(34, 34)
            btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_del.setToolTip("Đánh dấu xóa / Khôi phục dòng này")
            btn_del.toggled.connect(lambda checked, r=row_idx: self._on_delete_toggled(r, checked))
            self._del_buttons.append(btn_del)

            btn_wrap = QWidget()
            btn_wrap.setStyleSheet("background-color: transparent;")
            wrap_lay = QHBoxLayout(btn_wrap)
            wrap_lay.setContentsMargins(0, 0, 0, 0)
            wrap_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
            wrap_lay.addWidget(btn_del)
            self.table.setCellWidget(row_idx, 3, btn_wrap)

    def _on_row_text_changed(self, row_idx: int) -> None:
        editor = self._editors[row_idx]
        cur_txt = editor.toPlainText().strip()
        is_edited = cur_txt != self._orig_texts[row_idx].strip()
        if not self._deleted_flags[row_idx]:
            border = "#10B981" if is_edited else "#282B3A"
            editor.setStyleSheet(
                f"QPlainTextEdit {{ background:#15171F; color:#F4F4F5; border:1px solid {border}; "
                "border-radius:7px; padding:6px 10px; font-size:14px; }"
                "QPlainTextEdit:focus { border:1.5px solid #38BDF8; background:#191C26; }"
            )
        self._update_summary()

    def _on_delete_toggled(self, row_idx: int, checked: bool) -> None:
        self._deleted_flags[row_idx] = checked
        editor = self._editors[row_idx]
        editor.setEnabled(not checked)
        if checked:
            editor.setStyleSheet(
                "QPlainTextEdit { background:#201317; color:#71717A; border:1px solid #DC2626; "
                "border-radius:7px; padding:6px 10px; font-size:14px; }"
            )
        else:
            self._on_row_text_changed(row_idx)
        self._update_summary()

    def _focus_next_visible_row(self, from_row: int) -> None:
        for r in range(from_row + 1, len(self._editors)):
            if not self.table.isRowHidden(r) and not self._deleted_flags[r]:
                self.table.scrollToItem(self.table.item(r, 0))
                self._editors[r].setFocus()
                return

    def _apply_filters(self) -> None:
        mode = str(self.combo_filter.currentData() or "all")
        kw = self.txt_search.text().strip().lower()

        for r, editor in enumerate(self._editors):
            cur_txt = editor.toPlainText().strip()
            is_mod = self._deleted_flags[r] or (cur_txt != self._orig_texts[r].strip())
            visible = True
            if mode == "suspect" and not self._suspect_flags[r]:
                visible = False
            elif mode == "modified" and not is_mod:
                visible = False
            if visible and kw and kw not in cur_txt.lower():
                visible = False
            self.table.setRowHidden(r, not visible)

    def _update_summary(self) -> None:
        total = len(self._entries)
        with_img = sum(1 for e in self._entries if e.crop_jpeg is not None)
        suspects = sum(1 for s in self._suspect_flags if s)
        edited = sum(
            1
            for r, ed in enumerate(self._editors)
            if (not self._deleted_flags[r]) and (ed.toPlainText().strip() != self._orig_texts[r].strip())
        )
        deleted = sum(1 for d in self._deleted_flags if d)
        self.lbl_summary.setText(
            f"{total} dòng  •  Ảnh: {with_img}  •  Nghi ngờ: {suspects}  •  Sửa: {edited}  •  Xóa: {deleted}"
        )

    def _collect_current_entries(self) -> list[SubtitleEntry]:
        out: list[SubtitleEntry] = []
        for r, orig in enumerate(self._entries):
            if self._deleted_flags[r]:
                continue
            txt = self._editors[r].toPlainText().strip()
            if not txt:
                continue
            out.append(
                SubtitleEntry(
                    index=len(out) + 1,
                    start_ms=orig.start_ms,
                    end_ms=orig.end_ms,
                    text=txt,
                    confidence=orig.confidence,
                    crop_jpeg=orig.crop_jpeg,
                )
            )
        return out

    def on_export_html(self) -> None:
        cur_entries = self._collect_current_entries()
        if not cur_entries:
            QMessageBox.information(self, "Danh sách trống", "Không có phụ đề nào để xuất báo cáo.")
            return
        default_name = "doi_chieu_phude.html"
        if self._video_path:
            default_name = str(Path(self._video_path).with_name(f"{Path(self._video_path).stem}_doi_chieu.html"))
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Xuất báo cáo HTML đối chiếu ảnh & phụ đề",
            default_name,
            "HTML Report (*.html);;All Files (*.*)",
        )
        if not save_path:
            return
        try:
            title = Path(self._video_path).stem if self._video_path else "Đối chiếu Phụ đề"
            out = export_visual_qc_html(cur_entries, save_path, title=title)
            QMessageBox.information(
                self,
                "Xuất báo cáo thành công",
                f"Đã lưu báo cáo đối chiếu {len(cur_entries)} dòng (kèm ảnh màu gốc) tại:\n{out}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi xuất HTML", str(exc))

    def _on_save(self) -> None:
        self._result_entries = self._collect_current_entries()
        self.accept()

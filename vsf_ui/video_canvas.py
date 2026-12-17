"""Interactive video preview canvas with draggable & resizable ROI subtitle selector."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import QWidget

from vsf_core.models import ROIBox
from vsf_ui.icons import render_svg_pixmap

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts", ".m4v", ".wmv"}


class VideoCanvasWidget(QWidget):
    """Renders video frame with an intuitive dim-outside ROI overlay and drag-and-drop support."""

    roiChanged = Signal(object)  # Emits ROIBox
    videoFileDropped = Signal(str)
    openVideoRequested = Signal()

    _HANDLE_RADIUS = 7.0
    _HIT_MARGIN = 10.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 280)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

        self._qimage: QImage | None = None
        self._roi = ROIBox()
        self._drag_mode: str | None = None
        self._drag_start_pos = QPointF()
        self._drag_start_roi = ROIBox()
        self._drop_hover: bool = False
        self._empty_hover: bool = False
        self._empty_icon_pix = render_svg_pixmap("upload_video", "#818CF8", 28, stroke_width=1.8)
        self._empty_icon_hover_pix = render_svg_pixmap("upload_video", "#A5B4FC", 28, stroke_width=2.0)

    @property
    def roi(self) -> ROIBox:
        return self._roi

    def set_roi(self, roi: ROIBox, emit_signal: bool = False) -> None:
        self._roi = roi.normalized()
        self.update()
        if emit_signal:
            self.roiChanged.emit(self._roi)

    def set_frame_bgr(self, frame_bgr: np.ndarray | None) -> None:
        """Convert OpenCV BGR numpy array into a QImage and repaint."""
        if frame_bgr is None or frame_bgr.size == 0:
            self._qimage = None
            self.update()
            return
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        # .copy() detaches QImage memory safely from temporary numpy buffer
        self._qimage = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        self.update()

    def _compute_video_rect(self) -> QRectF:
        """Calculate aspect-ratio-preserving target rectangle inside widget bounds."""
        pad = 10.0
        avail_w = max(20.0, self.width() - 2 * pad)
        avail_h = max(20.0, self.height() - 2 * pad)
        if self._qimage is None or self._qimage.isNull():
            return QRectF(pad, pad, avail_w, avail_h)

        img_w = float(self._qimage.width())
        img_h = float(self._qimage.height())
        scale = min(avail_w / img_w, avail_h / img_h)
        draw_w = img_w * scale
        draw_h = img_h * scale
        x = pad + (avail_w - draw_w) / 2.0
        y = pad + (avail_h - draw_h) / 2.0
        return QRectF(x, y, draw_w, draw_h)

    def _roi_to_screen_rect(self, vrect: QRectF) -> QRectF:
        r = self._roi
        x1 = vrect.left() + r.left * vrect.width()
        y1 = vrect.top() + r.top * vrect.height()
        x2 = vrect.left() + r.right * vrect.width()
        y2 = vrect.top() + r.bottom * vrect.height()
        return QRectF(QPointF(x1, y1), QPointF(x2, y2))

    def _handle_points(self, srect: QRectF) -> dict[str, QPointF]:
        cx = srect.center().x()
        cy = srect.center().y()
        return {
            "tl": srect.topLeft(),
            "tr": srect.topRight(),
            "bl": srect.bottomLeft(),
            "br": srect.bottomRight(),
            "t": QPointF(cx, srect.top()),
            "b": QPointF(cx, srect.bottom()),
            "l": QPointF(srect.left(), cy),
            "r": QPointF(srect.right(), cy),
        }

    def _hit_test(self, pos: QPointF, vrect: QRectF) -> str | None:
        if self._qimage is None:
            return None
        srect = self._roi_to_screen_rect(vrect)
        for name, pt in self._handle_points(srect).items():
            if (pos - pt).manhattanLength() <= self._HIT_MARGIN * 1.3:
                return name
        if srect.contains(pos):
            return "move"
        return None

    def _update_cursor_for_mode(self, mode: str | None) -> None:
        cursor_map = {
            "tl": Qt.CursorShape.SizeFDiagCursor,
            "br": Qt.CursorShape.SizeFDiagCursor,
            "tr": Qt.CursorShape.SizeBDiagCursor,
            "bl": Qt.CursorShape.SizeBDiagCursor,
            "t": Qt.CursorShape.SizeVerCursor,
            "b": Qt.CursorShape.SizeVerCursor,
            "l": Qt.CursorShape.SizeHorCursor,
            "r": Qt.CursorShape.SizeHorCursor,
            "move": Qt.CursorShape.SizeAllCursor,
        }
        if mode in cursor_map:
            self.setCursor(cursor_map[mode])
        else:
            self.unsetCursor()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # True cinema OLED viewport background with subtle rounded frame
        bg_rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(bg_rect, 10, 10)
        painter.setClipPath(clip_path)
        painter.fillRect(bg_rect, QColor("#050507"))

        vrect = self._compute_video_rect()

        if self._qimage is None or self._qimage.isNull():
            drop_rect = vrect.adjusted(10, 10, -10, -10)
            active = self._drop_hover or self._empty_hover
            fill_col = (
                QColor(99, 102, 241, 24)
                if self._drop_hover
                else (QColor("#10121C") if self._empty_hover else QColor("#0B0C11"))
            )
            border_col = QColor("#6366F1") if active else QColor("#252838")
            painter.setBrush(fill_col)
            painter.setPen(QPen(border_col, 1.5, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(drop_rect, 12, 12)

            cx = drop_rect.center().x()
            cy = drop_rect.center().y()

            # Centered clickable upload icon badge
            badge_size = 54.0
            badge_rect = QRectF(cx - badge_size / 2, cy - 52, badge_size, badge_size)
            painter.setPen(QPen(QColor("#6366F1") if active else QColor("#31354D"), 1.4 if active else 1.2))
            painter.setBrush(QColor("#1C1F38") if active else QColor("#141624"))
            painter.drawRoundedRect(badge_rect, 14, 14)

            icon_pix = self._empty_icon_hover_pix if active else self._empty_icon_pix
            if not icon_pix.isNull():
                logical = icon_pix.deviceIndependentSize()
                painter.drawPixmap(
                    int(badge_rect.center().x() - logical.width() / 2),
                    int(badge_rect.center().y() - logical.height() / 2),
                    icon_pix,
                )

            # Title & helper copy (clean typography, zero emojis)
            painter.setPen(QColor("#FFFFFF") if active else QColor("#F4F4F5"))
            painter.setFont(QFont("Segoe UI", 12, QFont.Weight.DemiBold))
            title_rect = QRectF(drop_rect.left() + 16, cy + 12, drop_rect.width() - 32, 24)
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, "Kéo thả hoặc bấm để mở file Video")

            painter.setPen(QColor("#A1A1AA") if active else QColor("#71717A"))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Normal))
            sub_rect = QRectF(drop_rect.left() + 16, cy + 38, drop_rect.width() - 32, 22)
            painter.drawText(
                sub_rect,
                Qt.AlignmentFlag.AlignCenter,
                "Hỗ trợ MP4, MKV, AVI, MOV, WebM",
            )

            painter.setClipping(False)
            painter.setPen(QPen(QColor("#1E202B"), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(bg_rect, 10, 10)
            return

        # Draw video frame
        painter.drawImage(vrect, self._qimage)

        # Dim area outside ROI box
        srect = self._roi_to_screen_rect(vrect)
        outer_path = QPainterPath()
        outer_path.addRect(vrect)
        inner_path = QPainterPath()
        inner_path.addRect(srect)
        dim_path = outer_path.subtracted(inner_path)
        painter.fillPath(dim_path, QColor(5, 5, 8, 138))

        # Crisp NLE ROI rectangle
        painter.setPen(QPen(QColor(56, 189, 248, 210), 1.4))
        painter.setBrush(QColor(56, 189, 248, 14))
        painter.drawRect(srect)

        # DaVinci-style bold corner L-brackets
        arm = min(14.0, srect.width() * 0.22, srect.height() * 0.35)
        bracket_pen = QPen(QColor("#38BDF8"), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(bracket_pen)
        l, t, r_x, b = srect.left(), srect.top(), srect.right(), srect.bottom()
        # Top-left
        painter.drawLine(QPointF(l, t), QPointF(l + arm, t))
        painter.drawLine(QPointF(l, t), QPointF(l, t + arm))
        # Top-right
        painter.drawLine(QPointF(r_x, t), QPointF(r_x - arm, t))
        painter.drawLine(QPointF(r_x, t), QPointF(r_x, t + arm))
        # Bottom-left
        painter.drawLine(QPointF(l, b), QPointF(l + arm, b))
        painter.drawLine(QPointF(l, b), QPointF(l, b - arm))
        # Bottom-right
        painter.drawLine(QPointF(r_x, b), QPointF(r_x - arm, b))
        painter.drawLine(QPointF(r_x, b), QPointF(r_x, b - arm))

        # Sleek mid-edge grab pills (top, bottom, left, right)
        pts = self._handle_points(srect)
        painter.setPen(QPen(QColor("#09090B"), 1.2))
        painter.setBrush(QColor("#E0F2FE"))
        for key in ("t", "b"):
            pt = pts[key]
            painter.drawRoundedRect(QRectF(pt.x() - 9, pt.y() - 2.5, 18, 5), 2.5, 2.5)
        for key in ("l", "r"):
            pt = pts[key]
            painter.drawRoundedRect(QRectF(pt.x() - 2.5, pt.y() - 9, 5, 18), 2.5, 2.5)

        # Frosted dark floating ROI pill with live percentage readout & 2-line height hint
        w_pct = max(1, round((self._roi.right - self._roi.left) * 100))
        h_pct = max(1, round((self._roi.bottom - self._roi.top) * 100))
        narrow_roi = h_pct < 18
        label_text = (
            f"Vùng phụ đề ROI  •  {w_pct}% × {h_pct}%  •  Nên ≥ 20% để đủ sub 2 dòng"
            if narrow_roi
            else f"Vùng phụ đề ROI  •  {w_pct}% × {h_pct}%"
        )
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label_text) + 26
        th = fm.height() + 8
        pill_y = srect.top() - th - 6 if srect.top() - th - 6 >= vrect.top() else srect.top() + 6
        pill_rect = QRectF(srect.left(), pill_y, min(tw, vrect.width()), th)
        pill_border = QColor(245, 158, 11, 155) if narrow_roi else QColor(56, 189, 248, 120)
        dot_color = QColor("#FBBF24") if narrow_roi else QColor("#38BDF8")
        txt_color = QColor("#FDE68A") if narrow_roi else QColor("#E0F2FE")
        painter.setPen(QPen(pill_border, 1.0))
        painter.setBrush(QColor(9, 10, 14, 224))
        painter.drawRoundedRect(pill_rect, 6, 6)

        # Status dot inside pill
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        painter.drawEllipse(QPointF(pill_rect.left() + 10, pill_rect.center().y()), 3.0, 3.0)

        painter.setPen(txt_color)
        text_rect = pill_rect.adjusted(17, 0, -6, 0)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label_text)

        # Outer hairline viewport border
        painter.setClipping(False)
        painter.setPen(QPen(QColor("#1E202B"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(bg_rect, 10, 10)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            vrect = self._compute_video_rect()
            pos = event.position()
            if self._qimage is None or self._qimage.isNull():
                drop_rect = vrect.adjusted(10, 10, -10, -10)
                if drop_rect.contains(pos):
                    self.openVideoRequested.emit()
                return
            mode = self._hit_test(pos, vrect)
            if mode:
                self._drag_mode = mode
                self._drag_start_pos = pos
                self._drag_start_roi = ROIBox(
                    self._roi.left, self._roi.top, self._roi.right, self._roi.bottom
                )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        vrect = self._compute_video_rect()
        pos = event.position()

        if self._qimage is None or self._qimage.isNull():
            drop_rect = vrect.adjusted(10, 10, -10, -10)
            inside = drop_rect.contains(pos)
            if inside != self._empty_hover:
                self._empty_hover = inside
                self.update()
            if inside:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self.unsetCursor()
            return

        if self._drag_mode is None:
            self._update_cursor_for_mode(self._hit_test(pos, vrect))
            return

        if vrect.width() <= 1 or vrect.height() <= 1:
            return

        dx = (pos.x() - self._drag_start_pos.x()) / vrect.width()
        dy = (pos.y() - self._drag_start_pos.y()) / vrect.height()
        s = self._drag_start_roi
        mode = self._drag_mode

        if mode == "move":
            w = s.right - s.left
            h = s.bottom - s.top
            nl = max(0.0, min(1.0 - w, s.left + dx))
            nt = max(0.0, min(1.0 - h, s.top + dy))
            new_roi = ROIBox(nl, nt, nl + w, nt + h)
        else:
            nl, nt, nr, nb = s.left, s.top, s.right, s.bottom
            if "l" in mode:
                nl = min(nr - 0.04, max(0.0, s.left + dx))
            if "r" in mode:
                nr = max(nl + 0.04, min(1.0, s.right + dx))
            if "t" in mode:
                nt = min(nb - 0.04, max(0.0, s.top + dy))
            if "b" in mode:
                nb = max(nt + 0.04, min(1.0, s.bottom + dy))
            new_roi = ROIBox(nl, nt, nr, nb)

        self.set_roi(new_roi, emit_signal=True)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._empty_hover:
            self._empty_hover = False
            self.update()
        self.unsetCursor()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in VIDEO_EXTENSIONS:
                    self._drop_hover = True
                    self.update()
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragLeaveEvent(self, _event: QDragLeaveEvent) -> None:  # noqa: N802
        if self._drop_hover:
            self._drop_hover = False
            self.update()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self._drop_hover = False
        self.update()
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if Path(local).suffix.lower() in VIDEO_EXTENSIONS:
                self.videoFileDropped.emit(local)
                event.acceptProposedAction()
                return


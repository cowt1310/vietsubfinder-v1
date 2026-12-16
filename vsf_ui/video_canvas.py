"""Interactive video preview canvas with draggable & resizable ROI subtitle selector."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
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

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".ts", ".m4v", ".wmv"}


class VideoCanvasWidget(QWidget):
    """Renders video frame with an intuitive dim-outside ROI overlay and drag-and-drop support."""

    roiChanged = Signal(object)  # Emits ROIBox
    videoFileDropped = Signal(str)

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

        # Viewport background
        bg_rect = QRectF(0, 0, self.width(), self.height())
        painter.fillRect(bg_rect, QColor("#0a0c12"))

        vrect = self._compute_video_rect()

        if self._qimage is None or self._qimage.isNull():
            pen = QPen(QColor("#2d364d"), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(vrect.adjusted(12, 12, -12, -12), 12, 12)

            painter.setPen(QColor("#94a3b8"))
            font = QFont("Segoe UI", 13, QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.drawText(
                vrect,
                Qt.AlignmentFlag.AlignCenter,
                "🎬 Kéo thả file Video vào đây\nhoặc bấm nút 'Mở Video' ở góc trên",
            )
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
        painter.fillPath(dim_path, QColor(0, 0, 0, 125))

        # Glowing ROI border
        painter.setPen(QPen(QColor("#38bdf8"), 2.0))
        painter.setBrush(QColor(56, 189, 248, 22))
        painter.drawRect(srect)

        # Grab handles
        painter.setPen(QPen(QColor("#0f172a"), 1.5))
        painter.setBrush(QColor("#38bdf8"))
        r = self._HANDLE_RADIUS
        for pt in self._handle_points(srect).values():
            painter.drawEllipse(pt, r / 1.35, r / 1.35)

        # Floating ROI label pill
        label_text = "Vùng dò phụ đề (Kéo khung để chỉnh)"
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label_text) + 14
        th = fm.height() + 6
        pill_y = srect.top() - th - 4 if srect.top() - th - 4 >= vrect.top() else srect.top() + 4
        pill_rect = QRectF(srect.left(), pill_y, min(tw, vrect.width()), th)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 210))
        painter.drawRoundedRect(pill_rect, 4, 4)
        painter.setPen(QColor("#38bdf8"))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label_text)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._qimage is not None:
            vrect = self._compute_video_rect()
            pos = event.position()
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

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in VIDEO_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if Path(local).suffix.lower() in VIDEO_EXTENSIONS:
                self.videoFileDropped.emit(local)
                event.acceptProposedAction()
                return


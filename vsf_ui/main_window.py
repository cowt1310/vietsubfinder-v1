"""Main desktop window and background QThread worker for VideoSubFinder Modern."""

from __future__ import annotations

import os
from pathlib import Path
import time
import traceback
import cv2
from PySide6.QtCore import QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from vsf_core.detector import VideoMetadata, probe_video
from vsf_core.exporter import export_srt, parse_srt
from vsf_core.image_import import list_timed_images, run_image_import
from vsf_core.models import (
    LANGUAGE_CHOICES,
    ScanConfig,
    SubtitleEntry,
    ms_to_display_time,
)
from vsf_core.ocr_engine import SubtitleOCREngine, detect_compute_provider
from vsf_core.pipeline import run_extraction_pipeline
from vsf_core.vision_cleaner import encode_crop_jpeg
from vsf_ui.cleaner_dialog import SubtitleCleanerDialog
from vsf_ui.crop_inspector import CropInspectorWidget
from vsf_ui.icons import get_icon, render_app_logo_pixmap, render_svg_pixmap
from vsf_ui.review_dialog import SubtitleReviewDialog
from vsf_ui.subtitle_table import SubtitleTableWidget
from vsf_ui.video_canvas import VideoCanvasWidget


def _elide_middle(text: str, max_chars: int = 38) -> str:
    """Shorten long filenames cleanly in the middle so extensions & metadata remain readable."""
    if len(text) <= max_chars:
        return text
    keep_tail = 12
    keep_head = max(8, max_chars - keep_tail - 1)
    return f"{text[:keep_head]}…{text[-keep_tail:]}"


def _clean_device_label(raw: str) -> str:
    """Strip legacy emoji prefixes from provider labels so vector icon badges render cleanly."""
    cleaned = raw.lstrip("⚡🖥️💻🚀 ").strip()
    return cleaned or "CPU"


class ExtractionWorker(QThread):
    """Runs hardsub detection and GPU/CPU OCR off the UI thread."""

    statusChanged = Signal(str)
    deviceDetected = Signal(str)
    progressUpdated = Signal(float, float)  # percent, fps
    entryAdded = Signal(object)
    entryUpdated = Signal(object)
    scanCompleted = Signal(int, float, bool)  # total_entries, elapsed_sec, was_cancelled
    scanFailed = Signal(str)

    def __init__(
        self, video_path: str, config: ScanConfig, parent: QWidget | None = None, image_dir: str = ""
    ) -> None:
        super().__init__(parent)
        self.video_path = video_path
        self.image_dir = image_dir  # set = OCR saved subtitle images instead of scanning the video
        self.config = config
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            self.statusChanged.emit("Đang khởi tạo mô hình AI OCR...")
            engine = SubtitleOCREngine(
                language=self.config.language,
                prefer_gpu=self.config.prefer_gpu,
            )
            self.deviceDetected.emit(engine.device_label)

            if self._cancelled:
                self.scanCompleted.emit(0, 0.0, True)
                return

            if self.image_dir:
                self.statusChanged.emit("Đang nhận diện chữ từ thư mục ảnh phụ đề...")
                entries = run_image_import(
                    self.image_dir,
                    engine,
                    min_confidence=self.config.min_ocr_confidence,
                    on_progress=lambda pct, fps: self.progressUpdated.emit(pct, fps),
                    on_entry_added=lambda entry: self.entryAdded.emit(entry),
                    should_cancel=self.is_cancelled,
                )
                self.scanCompleted.emit(len(entries), time.perf_counter() - t0, self._cancelled)
                return

            self.statusChanged.emit("Đang quét khung hình & nhận diện phụ đề...")
            entries = run_extraction_pipeline(
                video_path=self.video_path,
                config=self.config,
                ocr_engine=engine,
                on_progress=lambda pct, fps: self.progressUpdated.emit(pct, fps),
                on_entry_added=lambda entry: self.entryAdded.emit(entry),
                on_entry_updated=lambda entry: self.entryUpdated.emit(entry),
                should_cancel=self.is_cancelled,
            )
            elapsed = time.perf_counter() - t0
            self.scanCompleted.emit(len(entries), elapsed, self._cancelled)
        except Exception as exc:
            tb = traceback.format_exc()
            self.scanFailed.emit(f"{exc}\n\n{tb}")


class MainWindow(QMainWindow):
    """Modern single-window VideoSubFinder studio."""

    def __init__(self, icon_path: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("VideoSubFinder Studio — Tách Hardsub & AI Vision OCR")
        self.resize(1340, 810)
        self.setMinimumSize(1120, 680)
        if icon_path and icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._video_meta: VideoMetadata | None = None
        self._preview_cap: cv2.VideoCapture | None = None
        self._last_preview_frame = None
        self._current_ms: int = 0
        self._trim_start_ms: int = 0
        self._trim_end_ms: int = 0
        self._worker: ExtractionWorker | None = None
        self._close_after_worker = False
        self._exported_rows: list[tuple[int, int, str]] = []
        self._last_export_dir: str = ""
        self._undo_stack: list[list[SubtitleEntry]] = []

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(40)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._build_ui()
        _, badge = detect_compute_provider(prefer_gpu=True)
        self._set_device_badge(badge)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Top Studio Chrome Bar
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(16, 10, 16, 10)
        top_layout.setSpacing(10)

        # Brand emblem + wordmark + STUDIO pill
        brand_wrap = QHBoxLayout()
        brand_wrap.setSpacing(9)

        lbl_emblem = QLabel()
        lbl_emblem.setFixedSize(34, 34)
        lbl_emblem.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_emblem.setPixmap(render_app_logo_pixmap(34))

        lbl_title = QLabel("VideoSubFinder")
        lbl_title.setObjectName("AppTitle")

        lbl_tag = QLabel("STUDIO")
        lbl_tag.setObjectName("BrandTag")
        lbl_tag.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        brand_wrap.addWidget(lbl_emblem)
        brand_wrap.addWidget(lbl_title)
        brand_wrap.addWidget(lbl_tag, 0, Qt.AlignmentFlag.AlignVCenter)

        # Hardware acceleration pill (vector icon + clean text)
        device_pill = QFrame()
        device_pill.setObjectName("DevicePill")
        dev_lay = QHBoxLayout(device_pill)
        dev_lay.setContentsMargins(9, 4, 11, 4)
        dev_lay.setSpacing(5)

        self._lbl_device_icon = QLabel()
        self._lbl_device_icon.setFixedSize(14, 14)
        self._lbl_device_icon.setPixmap(render_svg_pixmap("bolt", "#38BDF8", 13, stroke_width=2.1))

        self.lbl_device_badge = QLabel("GPU DirectML")
        self.lbl_device_badge.setObjectName("DeviceBadge")
        dev_lay.addWidget(self._lbl_device_icon)
        dev_lay.addWidget(self.lbl_device_badge)

        # Elided media info pill
        self.lbl_video_info = QLabel("Chưa mở video — Kéo thả file vào khung bên dưới")
        self.lbl_video_info.setObjectName("VideoInfoPill")
        self.lbl_video_info.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.lbl_video_info.setMinimumWidth(140)

        # Top-right file actions
        self.btn_open_video = QPushButton(" Mở Video")
        self.btn_open_video.setIcon(get_icon("folder_open", "#E4E4E7", 15))
        self.btn_open_video.setIconSize(QSize(15, 15))
        self.btn_open_video.clicked.connect(self.on_open_video_dialog)

        self.btn_import_srt = QPushButton(" Nhập .SRT")
        self.btn_import_srt.setIcon(get_icon("import_file", "#E4E4E7", 15))
        self.btn_import_srt.setIconSize(QSize(15, 15))
        self.btn_import_srt.clicked.connect(self.on_import_srt)

        self.btn_import_images = QPushButton(" Nhập ảnh sub")
        self.btn_import_images.setIcon(get_icon("import_file", "#E4E4E7", 15))
        self.btn_import_images.setIconSize(QSize(15, 15))
        self.btn_import_images.setToolTip(
            "Phương án 2: chọn thư mục ảnh phụ đề do tool đã lưu (…_sub_images) để OCR lại thành phụ đề"
        )
        self.btn_import_images.clicked.connect(self.on_import_images)

        self.btn_export_srt = QPushButton(" Xuất .SRT")
        self.btn_export_srt.setObjectName("PrimaryBtn")
        self.btn_export_srt.setIcon(get_icon("export_save", "#FFFFFF", 15))
        self.btn_export_srt.setIconSize(QSize(15, 15))
        self.btn_export_srt.setEnabled(False)
        self.btn_export_srt.clicked.connect(self.on_export_srt)

        top_layout.addLayout(brand_wrap)
        top_layout.addSpacing(4)
        top_layout.addWidget(device_pill)
        top_layout.addSpacing(4)
        top_layout.addWidget(self.lbl_video_info, 1)
        top_layout.addWidget(self.btn_open_video)
        top_layout.addWidget(self.btn_import_srt)
        top_layout.addWidget(self.btn_import_images)
        top_layout.addWidget(self.btn_export_srt)
        root_layout.addWidget(top_bar)

        # 2. Main Horizontal Splitter (Left: Cinema & Config | Right: Subtitle Studio)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setContentsMargins(14, 12, 14, 10)
        splitter.setHandleWidth(10)

        # --- Left Pane ---
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(10)

        self.video_canvas = VideoCanvasWidget()
        self.video_canvas.videoFileDropped.connect(self.load_video)
        self.video_canvas.openVideoRequested.connect(self.on_open_video_dialog)
        left_layout.addWidget(self.video_canvas, 1)

        # NLE Transport Row
        timeline_row = QHBoxLayout()
        timeline_row.setSpacing(10)

        self.btn_play = QPushButton()
        self.btn_play.setObjectName("IconBtn")
        self.btn_play.setIcon(get_icon("play", "#F4F4F5", 14))
        self.btn_play.setIconSize(QSize(14, 14))
        self.btn_play.setFixedSize(34, 32)
        self.btn_play.setToolTip("Phát / Tạm dừng xem trước")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.on_toggle_play)

        self.slider_timeline = QSlider(Qt.Orientation.Horizontal)
        self.slider_timeline.setRange(0, 0)
        self.slider_timeline.setEnabled(False)
        self.slider_timeline.valueChanged.connect(self.on_timeline_scrubbed)

        self.lbl_time = QLabel("00:00:00.000 / 00:00:00.000")
        self.lbl_time.setObjectName("MonoTimeLabel")

        timeline_row.addWidget(self.btn_play)
        timeline_row.addWidget(self.slider_timeline, 1)
        timeline_row.addWidget(self.lbl_time)
        left_layout.addLayout(timeline_row)

        # Trim Range Row
        trim_row = QHBoxLayout()
        trim_row.setSpacing(6)

        self.btn_set_start = QPushButton(" Điểm đầu")
        self.btn_set_start.setIcon(get_icon("trim_start", "#A1A1AA", 14))
        self.btn_set_start.setIconSize(QSize(14, 14))
        self.btn_set_start.setEnabled(False)
        self.btn_set_start.clicked.connect(self.on_set_trim_start)

        self.btn_set_end = QPushButton(" Điểm cuối")
        self.btn_set_end.setIcon(get_icon("trim_end", "#A1A1AA", 14))
        self.btn_set_end.setIconSize(QSize(14, 14))
        self.btn_set_end.setEnabled(False)
        self.btn_set_end.clicked.connect(self.on_set_trim_end)

        self.btn_reset_trim = QPushButton(" Toàn bộ")
        self.btn_reset_trim.setIcon(get_icon("reset", "#A1A1AA", 13))
        self.btn_reset_trim.setIconSize(QSize(13, 13))
        self.btn_reset_trim.setEnabled(False)
        self.btn_reset_trim.clicked.connect(self.on_reset_trim)

        self.lbl_trim_range = QLabel("Khoảng quét: Toàn bộ video")
        self.lbl_trim_range.setObjectName("MutedLabel")

        trim_row.addWidget(self.btn_set_start)
        trim_row.addWidget(self.btn_set_end)
        trim_row.addWidget(self.btn_reset_trim)
        trim_row.addStretch(1)
        trim_row.addWidget(self.lbl_trim_range)
        left_layout.addLayout(trim_row)

        # Scan Configuration SubCard
        opts_frame = QFrame()
        opts_frame.setObjectName("SubCard")
        opts_outer = QVBoxLayout(opts_frame)
        opts_outer.setContentsMargins(12, 10, 12, 11)
        opts_outer.setSpacing(9)

        opts_hdr = QHBoxLayout()
        opts_hdr.setSpacing(6)
        lbl_opts_ic = QLabel()
        lbl_opts_ic.setPixmap(render_svg_pixmap("sliders", "#71717A", 13, stroke_width=2.0))
        lbl_opts_ic.setFixedSize(14, 14)
        lbl_opts_title = QLabel("CẤU HÌNH TÁCH PHỤ ĐỀ")
        lbl_opts_title.setObjectName("MicroHeader")
        opts_hdr.addWidget(lbl_opts_ic)
        opts_hdr.addWidget(lbl_opts_title)
        opts_hdr.addStretch(1)
        opts_outer.addLayout(opts_hdr)

        opts_grid = QGridLayout()
        opts_grid.setContentsMargins(0, 0, 0, 0)
        opts_grid.setHorizontalSpacing(10)
        opts_grid.setVerticalSpacing(8)
        opts_grid.setColumnStretch(1, 1)
        opts_grid.setColumnStretch(3, 1)

        lbl_lang = QLabel("Ngôn ngữ & OCR")
        lbl_lang.setObjectName("MutedLabel")
        self.combo_lang = QComboBox()
        for code, label in LANGUAGE_CHOICES.items():
            self.combo_lang.addItem(label, code)
        opts_grid.addWidget(lbl_lang, 0, 0)
        opts_grid.addWidget(self.combo_lang, 0, 1, 1, 3)

        lbl_fps_opt = QLabel("Lấy mẫu (FPS)")
        lbl_fps_opt.setObjectName("MutedLabel")
        self.spin_sample_fps = QSpinBox()
        self.spin_sample_fps.setRange(2, 30)
        self.spin_sample_fps.setValue(15)
        self.spin_sample_fps.setToolTip(
            "15 FPS (~67–80ms/nhịp) giúp bắt trọn cả câu ngắn 0.3s (Recall tối đa). Giảm xuống 8–10 FPS nếu muốn quét nhanh hơn."
        )
        opts_grid.addWidget(lbl_fps_opt, 1, 0)
        opts_grid.addWidget(self.spin_sample_fps, 1, 1)

        lbl_conf_opt = QLabel("Ngưỡng tự tin")
        lbl_conf_opt.setObjectName("MutedLabel")
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.10, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.45)
        opts_grid.addWidget(lbl_conf_opt, 1, 2)
        opts_grid.addWidget(self.spin_conf, 1, 3)

        opts_outer.addLayout(opts_grid)

        divider = QFrame()
        divider.setObjectName("Divider")
        opts_outer.addWidget(divider)

        checks_grid = QGridLayout()
        checks_grid.setContentsMargins(0, 0, 0, 0)
        checks_grid.setHorizontalSpacing(12)
        checks_grid.setVerticalSpacing(6)

        self.chk_use_gpu = QCheckBox("Tăng tốc GPU (DirectML)")
        self.chk_use_gpu.setChecked(True)
        self.chk_use_gpu.setToolTip(
            "Card đồ họa lo phần tìm vị trí chữ trong ảnh (phần nặng nhất khi nhận diện).\n"
            "Giải mã video, so từng khung hình và đọc chữ tiếng Việt vẫn chạy bằng CPU,\n"
            "nên khi quét CPU vẫn lên cao. Muốn CPU nhẹ hơn: tích ô \"Nhường máy cho việc khác\"."
        )

        self.chk_kmeans = QCheckBox("Lọc nền K-Means (Nền rối)")
        self.chk_kmeans.setChecked(False)
        self.chk_kmeans.setToolTip(
            "Dùng thuật toán phân cụm màu K-Means bóc nền phức tạp trước khi đọc chữ."
        )

        self.chk_save_imgs = QCheckBox("Lưu kèm ảnh cắt phụ đề")
        self.chk_save_imgs.setChecked(False)

        checks_grid.addWidget(self.chk_use_gpu, 0, 0)
        checks_grid.addWidget(self.chk_kmeans, 0, 1)
        checks_grid.addWidget(self.chk_save_imgs, 1, 0)

        self.chk_original_rules = QCheckBox("Dò sub theo luật bản gốc (C++)")
        self.chk_original_rules.setToolTip(
            "Nên bật cho phim sub tiếng Việt: ít sót, ít rác và nhanh hơn cách dò cũ. Bỏ tích để dùng cách dò cũ.\n"
            "Chỉ nhận chữ đứng yên ít nhất 8 khung hình và nằm giữa màn hình, giống VideoSubFinder gốc.\n"
            "Ít rác hơn và không cắt đôi câu dài, nhưng xét mọi khung hình nên không dùng ô Lấy mẫu (FPS).\n"
            "Tiếng Việt: tự bỏ dòng chữ Trung và watermark mờ. Sub lệch trái/phải: tích thêm ô bên dưới."
        )
        self.chk_original_rules.toggled.connect(self.spin_sample_fps.setDisabled)
        checks_grid.addWidget(self.chk_original_rules, 1, 1)

        self.chk_any_alignment = QCheckBox("Sub nằm lệch trái hoặc phải")
        self.chk_any_alignment.setChecked(False)
        self.chk_any_alignment.setEnabled(False)
        self.chk_any_alignment.setToolTip(
            "Chỉ dùng cùng luật bản gốc: nhận cả chữ không nằm giữa màn hình.\n"
            "Phim có sub ở giữa thì để trống ô này, vì bật lên sẽ quét lâu hơn và nhiều rác hơn."
        )
        self.chk_original_rules.toggled.connect(self.chk_any_alignment.setEnabled)
        checks_grid.addWidget(self.chk_any_alignment, 2, 1)

        self.chk_share_cpu = QCheckBox("Nhường máy cho việc khác")
        self.chk_share_cpu.setChecked(False)
        self.chk_share_cpu.setToolTip(
            "Tích khi vừa quét vừa chơi game hoặc làm việc khác: chỉ dùng khoảng 50% CPU, máy mát hơn, quét lâu hơn.\n"
            "Để trống: quét nhanh nhất. Chương trình khác vẫn luôn được ưu tiên trước. Kết quả hai cách như nhau.\n"
            "Chỉ có tác dụng khi dò sub theo luật bản gốc."
        )
        checks_grid.addWidget(self.chk_share_cpu, 2, 0)
        # Measured on Vietnamese films only, so other languages start with the old detector
        self.combo_lang.currentIndexChanged.connect(
            lambda _: self.chk_original_rules.setChecked(self.combo_lang.currentData() == "vi")
        )
        self.chk_original_rules.setChecked(self.combo_lang.currentData() == "vi")
        opts_outer.addLayout(checks_grid)

        left_layout.addWidget(opts_frame)

        # Primary Scan Action Row
        action_row = QHBoxLayout()
        action_row.setSpacing(10)

        self.btn_start = QPushButton(" Bắt đầu tách Hardsub")
        self.btn_start.setObjectName("StartBtn")
        self.btn_start.setIcon(get_icon("scan_start", "#FFFFFF", 17))
        self.btn_start.setIconSize(QSize(17, 17))
        self.btn_start.setMinimumHeight(40)
        self.btn_start.setEnabled(False)
        self.btn_start.clicked.connect(self.on_start_scan)

        self.btn_stop = QPushButton(" Dừng lại")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setIcon(get_icon("stop", "#FFFFFF", 13))
        self.btn_stop.setIconSize(QSize(13, 13))
        self.btn_stop.setMinimumHeight(40)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.on_stop_scan)

        action_row.addWidget(self.btn_start, 1)
        action_row.addWidget(self.btn_stop)
        left_layout.addLayout(action_row)

        # --- Right Pane (Subtitle Studio & Live QC) ---
        right_card = QFrame()
        right_card.setObjectName("Card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(9)

        # Header Row 1: Title + Count Pill + Search + Electric Indigo AI + Review
        table_header = QHBoxLayout()
        table_header.setSpacing(8)

        lbl_table_title = QLabel("Danh sách phụ đề")
        lbl_table_title.setObjectName("SectionTitle")

        self.lbl_sub_count = QLabel("0 dòng")
        self.lbl_sub_count.setObjectName("CountPill")

        self.txt_filter = QLineEdit()
        self.txt_filter.setPlaceholderText("Tìm nhanh...")
        self.txt_filter.setClearButtonEnabled(True)
        self.txt_filter.addAction(
            get_icon("search", "#71717A", 14),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self.txt_filter.setMaximumWidth(175)
        self.txt_filter.textChanged.connect(self._on_filter_changed)

        self.btn_clean_subs = QPushButton(" Lọc rác && AI")
        self.btn_clean_subs.setObjectName("AIBtn")
        self.btn_clean_subs.setIcon(get_icon("sparkles", "#FFFFFF", 15))
        self.btn_clean_subs.setIconSize(QSize(15, 15))
        self.btn_clean_subs.setEnabled(False)
        self.btn_clean_subs.setToolTip("Lọc dòng rác OCR, gộp câu trùng và chuẩn hóa bằng Hybrid AI Vision")
        self.btn_clean_subs.clicked.connect(self.on_open_cleaner_dialog)

        self.btn_review_subs = QPushButton(" Đối chiếu ảnh")
        self.btn_review_subs.setIcon(get_icon("eye", "#E4E4E7", 15))
        self.btn_review_subs.setIconSize(QSize(15, 15))
        self.btn_review_subs.setEnabled(False)
        self.btn_review_subs.setToolTip("Mở bảng đối chiếu song song ảnh gốc & phụ đề cho nhiều câu cùng lúc")
        self.btn_review_subs.clicked.connect(self.on_open_review_dialog)

        table_header.addWidget(lbl_table_title)
        table_header.addWidget(self.lbl_sub_count)
        table_header.addStretch(1)
        table_header.addWidget(self.txt_filter)
        table_header.addWidget(self.btn_clean_subs)
        table_header.addWidget(self.btn_review_subs)
        right_layout.addLayout(table_header)

        # Header Row 2: Quiet Ghost Utility Actions
        table_actions = QHBoxLayout()
        table_actions.setSpacing(4)

        self.btn_undo = QPushButton(" Hoàn tác")
        self.btn_undo.setObjectName("GhostBtn")
        self.btn_undo.setIcon(get_icon("undo", "#A1A1AA", 14))
        self.btn_undo.setIconSize(QSize(14, 14))
        self.btn_undo.setEnabled(False)
        self.btn_undo.setToolTip("Khôi phục danh sách phụ đề trước lần lọc/sửa/xóa gần nhất")
        self.btn_undo.clicked.connect(self.on_undo_table)

        self.btn_add_row = QPushButton(" Thêm dòng")
        self.btn_add_row.setObjectName("GhostBtn")
        self.btn_add_row.setIcon(get_icon("plus", "#A1A1AA", 14))
        self.btn_add_row.setIconSize(QSize(14, 14))
        self.btn_add_row.clicked.connect(self._on_add_row)

        self.btn_del_row = QPushButton(" Xóa")
        self.btn_del_row.setObjectName("GhostDangerBtn")
        self.btn_del_row.setIcon(get_icon("trash", "#A1A1AA", 14))
        self.btn_del_row.setIconSize(QSize(14, 14))
        self.btn_del_row.clicked.connect(self._on_delete_selected)

        self.btn_clear_all = QPushButton(" Xóa hết")
        self.btn_clear_all.setObjectName("GhostDangerBtn")
        self.btn_clear_all.setIcon(get_icon("clear_all", "#A1A1AA", 14))
        self.btn_clear_all.setIconSize(QSize(14, 14))
        self.btn_clear_all.clicked.connect(self._on_clear_all)

        table_actions.addWidget(self.btn_undo)
        table_actions.addStretch(1)
        table_actions.addWidget(self.btn_add_row)
        table_actions.addWidget(self.btn_del_row)
        table_actions.addWidget(self.btn_clear_all)
        right_layout.addLayout(table_actions)

        self.sub_table = SubtitleTableWidget()
        self.sub_table.seekRequested.connect(self.seek_to_ms)
        self.sub_table.countChanged.connect(self._on_table_count_changed)
        self.sub_table.rowSelected.connect(self._on_table_row_selected)
        right_layout.addWidget(self.sub_table, 1)

        self.crop_inspector = CropInspectorWidget()
        self.crop_inspector.textChangedForRow.connect(self._on_inspector_text_changed)
        self.crop_inspector.navigateRequested.connect(self._on_inspector_navigate)
        self.crop_inspector.deleteRowRequested.connect(self._on_inspector_delete_row)
        right_layout.addWidget(self.crop_inspector)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setStretchFactor(0, 11)
        splitter.setStretchFactor(1, 11)
        root_layout.addWidget(splitter, 1)

        # 3. Bottom Studio Footer Bar
        footer = QFrame()
        footer.setObjectName("FooterBar")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(16, 8, 16, 8)
        footer_layout.setSpacing(12)

        self.lbl_status = QLabel("Sẵn sàng — Hãy mở một video để bắt đầu.")
        self.lbl_status.setObjectName("MutedLabel")

        self.lbl_fps = QLabel("-- FPS")
        self.lbl_fps.setObjectName("MonoTimeLabel")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("0.0%")
        self.progress_bar.setFixedWidth(240)

        footer_layout.addWidget(self.lbl_status, 1)
        footer_layout.addWidget(self.lbl_fps)
        footer_layout.addWidget(self.progress_bar)
        root_layout.addWidget(footer)

        # Consistent pointing-hand cursor across clickable interactive controls
        for w in (
            self.btn_open_video,
            self.btn_import_srt,
            self.btn_import_images,
            self.btn_export_srt,
            self.btn_play,
            self.slider_timeline,
            self.btn_set_start,
            self.btn_set_end,
            self.btn_reset_trim,
            self.combo_lang,
            self.chk_use_gpu,
            self.chk_kmeans,
            self.chk_save_imgs,
            self.chk_original_rules,
            self.chk_any_alignment,
            self.chk_share_cpu,
            self.btn_start,
            self.btn_stop,
            self.btn_clean_subs,
            self.btn_review_subs,
            self.btn_undo,
            self.btn_add_row,
            self.btn_del_row,
            self.btn_clear_all,
        ):
            w.setCursor(Qt.CursorShape.PointingHandCursor)

    def _set_device_badge(self, raw_label: str) -> None:
        clean = _clean_device_label(raw_label)
        self.lbl_device_badge.setText(clean)
        is_gpu = "gpu" in clean.lower() or "directml" in clean.lower() or "cuda" in clean.lower()
        icon_name = "bolt" if is_gpu else "cpu"
        icon_color = "#38BDF8" if is_gpu else "#A1A1AA"
        self._lbl_device_icon.setPixmap(render_svg_pixmap(icon_name, icon_color, 13, stroke_width=2.1))

    # ------------------------------------------------------------------
    # Video Loading & Preview Playback
    # ------------------------------------------------------------------
    def on_open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file Video có Hardsub",
            self._last_export_dir or "",
            "Video Files (*.mp4 *.mkv *.avi *.mov *.webm *.flv *.ts *.m4v *.wmv);;All Files (*.*)",
        )
        if path:
            self.load_video(path)

    def load_video(self, video_path: str) -> None:
        self._stop_preview_playback()
        if self._preview_cap is not None:
            self._preview_cap.release()
            self._preview_cap = None

        try:
            meta = probe_video(video_path)
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi mở Video", str(exc))
            return

        self._video_meta = meta
        self._last_export_dir = str(Path(video_path).parent)
        self._preview_cap = cv2.VideoCapture(meta.path)
        self._play_timer.setInterval(max(15, int(round(1000.0 / max(10.0, meta.fps)))))

        self._trim_start_ms = 0
        self._trim_end_ms = meta.duration_ms
        self._update_trim_label()

        self.slider_timeline.blockSignals(True)
        self.slider_timeline.setRange(0, max(0, meta.duration_ms))
        self.slider_timeline.setValue(0)
        self.slider_timeline.blockSignals(False)

        for w in (
            self.slider_timeline,
            self.btn_play,
            self.btn_set_start,
            self.btn_set_end,
            self.btn_reset_trim,
            self.btn_start,
        ):
            w.setEnabled(True)

        short_name = _elide_middle(Path(meta.path).name, max_chars=38)
        self.lbl_video_info.setText(
            f"{short_name}  •  {meta.width}×{meta.height}  •  {meta.fps:.2f} FPS  •  {ms_to_display_time(meta.duration_ms)}"
        )
        self.lbl_video_info.setToolTip(meta.path)
        self.lbl_status.setText("Đã tải video. Kéo khung màu xanh bao quanh vùng phụ đề rồi bấm 'Bắt đầu tách Hardsub'.")

        # Jump slightly into the video (or 0ms) to render initial preview
        initial_ms = min(1000, meta.duration_ms // 5) if meta.duration_ms > 0 else 0
        self.seek_to_ms(initial_ms)

    def seek_to_ms(self, target_ms: int) -> None:
        if self._preview_cap is None or self._video_meta is None:
            return
        clamped = max(0, min(self._video_meta.duration_ms, target_ms))
        self._current_ms = clamped

        if self.slider_timeline.value() != clamped:
            self.slider_timeline.blockSignals(True)
            self.slider_timeline.setValue(clamped)
            self.slider_timeline.blockSignals(False)

        self._preview_cap.set(cv2.CAP_PROP_POS_MSEC, clamped)
        ok, frame = self._preview_cap.read()
        if ok and frame is not None:
            self._last_preview_frame = frame
            self.video_canvas.set_frame_bgr(frame)
        self._update_time_label()

    def on_timeline_scrubbed(self, value_ms: int) -> None:
        self._stop_preview_playback()
        self.seek_to_ms(value_ms)

    def on_toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._stop_preview_playback()
        else:
            if self._preview_cap is None or self._video_meta is None:
                return
            if self._current_ms >= self._video_meta.duration_ms - 80:
                self.seek_to_ms(0)
            self.btn_play.setIcon(get_icon("pause", "#38BDF8", 14))
            self._play_timer.start()

    def _stop_preview_playback(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
        self.btn_play.setIcon(get_icon("play", "#F4F4F5", 14))

    def _on_play_tick(self) -> None:
        if self._preview_cap is None or self._video_meta is None:
            self._stop_preview_playback()
            return
        ok, frame = self._preview_cap.read()
        if not ok or frame is None:
            self._stop_preview_playback()
            return
        pos_ms = int(self._preview_cap.get(cv2.CAP_PROP_POS_MSEC))
        self._current_ms = max(self._current_ms, pos_ms)
        self.video_canvas.set_frame_bgr(frame)
        self.slider_timeline.blockSignals(True)
        self.slider_timeline.setValue(min(self._video_meta.duration_ms, self._current_ms))
        self.slider_timeline.blockSignals(False)
        self._update_time_label()
        if self._current_ms >= self._video_meta.duration_ms:
            self._stop_preview_playback()

    def _update_time_label(self) -> None:
        total = self._video_meta.duration_ms if self._video_meta else 0
        self.lbl_time.setText(f"{ms_to_display_time(self._current_ms)} / {ms_to_display_time(total)}")

    # ------------------------------------------------------------------
    # Trim Range Controls
    # ------------------------------------------------------------------
    def on_set_trim_start(self) -> None:
        if not self._video_meta:
            return
        self._trim_start_ms = min(self._current_ms, max(0, self._trim_end_ms - 500))
        self._update_trim_label()

    def on_set_trim_end(self) -> None:
        if not self._video_meta:
            return
        self._trim_end_ms = max(self._current_ms, self._trim_start_ms + 500)
        self._update_trim_label()

    def on_reset_trim(self) -> None:
        if not self._video_meta:
            return
        self._trim_start_ms = 0
        self._trim_end_ms = self._video_meta.duration_ms
        self._update_trim_label()

    def _update_trim_label(self) -> None:
        if not self._video_meta:
            self.lbl_trim_range.setText("Khoảng quét: Toàn bộ video")
            return
        if self._trim_start_ms <= 0 and self._trim_end_ms >= self._video_meta.duration_ms:
            self.lbl_trim_range.setText("Khoảng quét: Toàn bộ video")
        else:
            self.lbl_trim_range.setText(
                f"Khoảng quét: {ms_to_display_time(self._trim_start_ms)} → {ms_to_display_time(self._trim_end_ms)}"
            )

    # ------------------------------------------------------------------
    # Extraction Pipeline Execution
    # ------------------------------------------------------------------
    def on_start_scan(self) -> None:
        if self._video_meta is None or self._worker is not None:
            return

        self._stop_preview_playback()

        if self.sub_table.rowCount() > 0:
            ans = QMessageBox.question(
                self,
                "Xác nhận quét mới",
                "Bảng hiện đang có phụ đề. Bạn có muốn xóa danh sách cũ để quét mới không?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                return
            if ans == QMessageBox.StandardButton.Yes:
                self._push_undo_snapshot()
                self.sub_table.clear_entries()

        lang_code = str(self.combo_lang.currentData())
        save_imgs_dir = ""
        if self.chk_save_imgs.isChecked() or lang_code == "images_only":
            vpath = Path(self._video_meta.path)
            save_imgs_dir = str(vpath.parent / f"{vpath.stem}_sub_images")

        cfg = ScanConfig(
            roi=self.video_canvas.roi,
            start_ms=self._trim_start_ms,
            end_ms=self._trim_end_ms,
            sample_fps=float(self.spin_sample_fps.value()),
            language=lang_code,
            use_kmeans_filter=self.chk_kmeans.isChecked(),
            min_ocr_confidence=float(self.spin_conf.value()),
            prefer_gpu=self.chk_use_gpu.isChecked(),
            share_cpu=self.chk_share_cpu.isChecked(),
            save_images_dir=save_imgs_dir,
            detector="original" if self.chk_original_rules.isChecked() else "default",
            text_alignment="any" if self.chk_any_alignment.isChecked() else "center",
        )

        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("0.0%")
        self.btn_start.setEnabled(False)
        self.btn_open_video.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self._start_worker(ExtractionWorker(self._video_meta.path, cfg, self))

    def _start_worker(self, worker: ExtractionWorker) -> None:
        self.btn_import_images.setEnabled(False)
        self._worker = worker
        self._worker.statusChanged.connect(self.lbl_status.setText)
        self._worker.deviceDetected.connect(self._set_device_badge)
        self._worker.progressUpdated.connect(self._on_worker_progress)
        self._worker.entryAdded.connect(self._on_worker_entry_added)
        self._worker.entryUpdated.connect(self._on_worker_entry_updated)
        self._worker.scanCompleted.connect(self._on_worker_completed)
        self._worker.scanFailed.connect(self._on_worker_failed)
        self._worker.start()

    def on_stop_scan(self) -> None:
        if self._worker is not None:
            self.lbl_status.setText("Đang dừng tiến trình quét...")
            self.btn_stop.setEnabled(False)
            self._worker.request_cancel()

    def _on_worker_progress(self, pct: float, fps: float) -> None:
        self.progress_bar.setValue(int(round(pct * 10.0)))
        self.progress_bar.setFormat(f"{pct:.1f}%")
        self.lbl_fps.setText(f"{fps:.0f} FPS")

    def _on_worker_entry_added(self, entry: SubtitleEntry) -> None:
        self.sub_table.add_entry(entry, auto_scroll=True)

    def _on_worker_entry_updated(self, entry: SubtitleEntry) -> None:
        self.sub_table.update_last_entry(entry)

    def _on_worker_completed(self, total_count: int, elapsed: float, cancelled: bool) -> None:
        self._cleanup_worker()
        if cancelled:
            self.lbl_status.setText(
                f"Đã dừng quét theo yêu cầu ({self.sub_table.rowCount()} dòng thu được sau {elapsed:.1f}s)."
            )
        else:
            self.progress_bar.setValue(1000)
            self.progress_bar.setFormat("100.0%")
            self.lbl_status.setText(
                f"Hoàn tất — tách được {total_count} dòng phụ đề trong {elapsed:.1f}s. "
                f"Chọn từng dòng để đối chiếu ảnh bên dưới hoặc bấm 'Lọc rác & AI'."
            )
        if self.sub_table.rowCount() > 0:
            cur = self.sub_table.currentRow()
            if cur < 0:
                self.sub_table.selectRow(0)
                self._on_table_row_selected(0)
            else:
                self._on_table_row_selected(cur)

    def _on_worker_failed(self, err_msg: str) -> None:
        self._cleanup_worker()
        self.lbl_status.setText("Có lỗi xảy ra trong quá trình quét.")
        QMessageBox.critical(self, "Lỗi xử lý OCR / Video", err_msg)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.wait(3000)
            self._worker.deleteLater()
            self._worker = None
        self.btn_start.setEnabled(self._video_meta is not None)
        self.btn_open_video.setEnabled(True)
        self.btn_import_images.setEnabled(True)
        self.btn_stop.setEnabled(False)

    # ------------------------------------------------------------------
    # Table Actions & SRT Import/Export
    # ------------------------------------------------------------------
    def _on_table_count_changed(self, count: int) -> None:
        self.lbl_sub_count.setText(f"{count} dòng")
        self.btn_export_srt.setEnabled(count > 0)
        self.btn_clean_subs.setEnabled(count > 0)
        self.btn_review_subs.setEnabled(count > 0)
        if count == 0:
            self.crop_inspector.clear_selection()

    def _on_table_row_selected(self, row: int) -> None:
        entry = self.sub_table.get_entry_at(row)
        if entry is None:
            self.crop_inspector.clear_selection()
            return
        # If row has no cached RAM crop (e.g. imported .SRT), grab it live from current open video
        if entry.crop_jpeg is None and self._preview_cap is not None and self._video_meta is not None:
            mid_ms = (entry.start_ms + max(entry.start_ms, entry.end_ms)) // 2
            self.seek_to_ms(mid_ms)
            if self._last_preview_frame is not None:
                h, w = self._last_preview_frame.shape[:2]
                x1, y1, x2, y2 = self.video_canvas.roi.to_pixel_rect(w, h)
                jpg = encode_crop_jpeg(self._last_preview_frame[y1:y2, x1:x2])
                if jpg is not None:
                    entry.crop_jpeg = jpg
                    self.sub_table.set_row_crop_jpeg(row, jpg)
        self.crop_inspector.show_entry(row, self.sub_table.rowCount(), entry)

    def _on_inspector_text_changed(self, row: int, new_text: str) -> None:
        self.sub_table.update_row_text(row, new_text)

    def _on_inspector_navigate(self, step: int) -> None:
        cur = self.sub_table.currentRow()
        if cur < 0:
            cur = 0
        nxt = self.sub_table.select_next_visible_row(cur, step)
        if nxt >= 0:
            self._on_table_row_selected(nxt)

    def _on_inspector_delete_row(self, row: int) -> None:
        if 0 <= row < self.sub_table.rowCount():
            self._push_undo_snapshot()
            self.sub_table.selectRow(row)
            self.sub_table.delete_selected_rows()

    def on_open_review_dialog(self) -> None:
        entries = self.sub_table.get_entries()
        if not entries:
            return
        video_path = self._video_meta.path if self._video_meta is not None else None
        roi = self.video_canvas.roi if self._video_meta is not None else None
        dlg = SubtitleReviewDialog(entries, video_path=video_path, roi=roi, parent=self)
        if dlg.exec() == SubtitleReviewDialog.DialogCode.Accepted:
            self._push_undo_snapshot()
            updated = dlg.reviewed_entries
            self.sub_table.replace_entries(updated)
            self.lbl_status.setText(
                f"Đã lưu kết quả đối chiếu ảnh: còn {len(updated)} dòng. "
                f"Bấm 'Hoàn tác' nếu muốn quay lại bản trước."
            )

    def _push_undo_snapshot(self) -> None:
        snap = self.sub_table.get_entries()
        if not snap:
            return
        self._undo_stack.append(snap)
        if len(self._undo_stack) > 15:
            self._undo_stack.pop(0)
        self.btn_undo.setEnabled(True)

    def on_undo_table(self) -> None:
        if not self._undo_stack:
            return
        prev_entries = self._undo_stack.pop()
        self.sub_table.replace_entries(prev_entries)
        self.btn_undo.setEnabled(len(self._undo_stack) > 0)
        self.lbl_status.setText(f"Đã hoàn tác — khôi phục lại {len(prev_entries)} dòng phụ đề.")

    def on_open_cleaner_dialog(self) -> None:
        entries = self.sub_table.get_entries()
        if not entries:
            return
        lang_hint = self.combo_lang.currentText()
        video_path = self._video_meta.path if self._video_meta is not None else None
        roi = self.video_canvas.roi if self._video_meta is not None else None
        dlg = SubtitleCleanerDialog(
            entries,
            language_hint=lang_hint,
            video_path=video_path,
            roi=roi,
            parent=self,
        )
        if dlg.exec() == SubtitleCleanerDialog.DialogCode.Accepted and dlg.last_report is not None:
            self._push_undo_snapshot()
            rep = dlg.last_report
            self.sub_table.replace_entries(rep.entries)
            self.lbl_status.setText(
                f"Đã lọc sạch xong: còn {len(rep.entries)} dòng "
                f"(xóa {rep.removed_count}, gộp {rep.merged_count}, sửa {rep.edited_count}). "
                f"Bấm 'Hoàn tác' nếu muốn quay lại."
            )

    def _on_filter_changed(self, text: str) -> None:
        self.sub_table.filter_rows(text)

    def _on_add_row(self) -> None:
        self.sub_table.insert_blank_row(self._current_ms)

    def _on_delete_selected(self) -> None:
        if self.sub_table.selectedIndexes():
            self._push_undo_snapshot()
        self.sub_table.delete_selected_rows()

    def _on_clear_all(self) -> None:
        if self.sub_table.rowCount() == 0:
            return
        ans = QMessageBox.question(
            self,
            "Xóa toàn bộ bảng",
            "Bạn chắc chắn muốn xóa tất cả các dòng phụ đề hiện có trên bảng?",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._push_undo_snapshot()
            self.sub_table.clear_entries()

    def on_import_srt(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Nhập file phụ đề .SRT",
            self._last_export_dir or "",
            "SubRip Subtitle (*.srt);;All Files (*.*)",
        )
        if not path:
            return
        try:
            content = Path(path).read_text(encoding="utf-8-sig")
            entries = parse_srt(content)
            if not entries:
                QMessageBox.warning(
                    self,
                    "Không đọc được phụ đề",
                    f"Không tìm thấy dòng phụ đề hợp lệ nào trong {Path(path).name}. Bảng hiện tại được giữ nguyên.",
                )
                return
            if self.sub_table.rowCount() > 0:
                ans = QMessageBox.question(
                    self,
                    "Thay thế bảng phụ đề",
                    f"Nhập {len(entries)} dòng từ {Path(path).name} sẽ thay thế "
                    f"{self.sub_table.rowCount()} dòng đang có trên bảng.\n"
                    f"Bạn vẫn có thể bấm 'Hoàn tác' để lấy lại bảng cũ. Tiếp tục?",
                )
                if ans != QMessageBox.StandardButton.Yes:
                    return
                self._push_undo_snapshot()
            self.sub_table.clear_entries()
            for item in entries:
                self.sub_table.add_entry(item, auto_scroll=False)
            self.lbl_status.setText(f"Đã nhập {len(entries)} dòng từ {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi đọc file .SRT", str(exc))

    def on_import_images(self) -> None:
        if self._worker is not None:
            return
        folder = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục ảnh phụ đề đã lưu (…_sub_images)",
            str(Path(self._video_meta.path).parent) if self._video_meta else (self._last_export_dir or ""),
        )
        if not folder:
            return
        count = len(list_timed_images(folder))
        if count == 0:
            QMessageBox.warning(
                self,
                "Không có ảnh phụ đề",
                "Thư mục này không có ảnh nào có mốc thời gian trong tên file, ví dụ "
                "sub_0001_00_00_52_766__00_00_53_565.jpg (tool này) hoặc 0_00_52_766__0_00_53_565_….jpeg (VideoSubFinder gốc).",
            )
            return
        mode_box = QMessageBox(self)
        mode_box.setWindowTitle("Cách đọc chữ")
        mode_box.setText(
            f"Thư mục có {count} ảnh. Đọc chữ bằng cách nào?\n\n"
            f"• OCR trong máy: khoảng {max(1, round(count * 0.15 / 60))} phút với GPU.\n"
            f"• Không OCR: nạp ảnh vào bảng ngay (chữ trống), sau đó bấm 'Lọc rác & AI' → 'AI Vision Toàn bộ' để AI đọc."
        )
        btn_ocr = mode_box.addButton("OCR trong máy", QMessageBox.ButtonRole.AcceptRole)
        btn_no_ocr = mode_box.addButton("Không OCR (để AI Vision đọc)", QMessageBox.ButtonRole.AcceptRole)
        mode_box.addButton("Hủy", QMessageBox.ButtonRole.RejectRole)
        mode_box.exec()
        if mode_box.clickedButton() not in (btn_ocr, btn_no_ocr):
            return
        skip_ocr = mode_box.clickedButton() is btn_no_ocr
        if self.sub_table.rowCount() > 0:
            ans = QMessageBox.question(
                self,
                "Thay thế bảng phụ đề",
                f"Nhận diện {count} ảnh sẽ thay thế {self.sub_table.rowCount()} dòng đang có trên bảng.\n"
                f"Bạn vẫn có thể bấm 'Hoàn tác' để lấy lại bảng cũ. Tiếp tục?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            self._push_undo_snapshot()
        self.sub_table.clear_entries()
        self._stop_preview_playback()

        lang_code = str(self.combo_lang.currentData())
        # "images_only" engine loads no OCR model, so recognize_crop returns "" instantly
        cfg = ScanConfig(
            language="images_only" if skip_ocr else ("vi" if lang_code == "images_only" else lang_code),
            min_ocr_confidence=float(self.spin_conf.value()),
            prefer_gpu=self.chk_use_gpu.isChecked(),
        )
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("0.0%")
        self.btn_start.setEnabled(False)
        self.btn_open_video.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self._start_worker(ExtractionWorker("", cfg, self, image_dir=folder))

    def on_export_srt(self) -> None:
        entries = self.sub_table.get_entries()
        if not any(e.text.strip() for e in entries):
            QMessageBox.information(self, "Chưa có dữ liệu", "Bảng phụ đề chưa có dòng nào có chữ.")
            return

        default_path = "subtitles.srt"
        if self._video_meta is not None:
            vp = Path(self._video_meta.path)
            default_path = str(vp.with_suffix(".srt"))

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu file phụ đề .SRT",
            default_path,
            "SubRip Subtitle (*.srt)",
        )
        if not save_path:
            return

        try:
            out = export_srt(entries, save_path)
            self._last_export_dir = str(out.parent)
            self._exported_rows = self._table_signature()
            n_written = sum(1 for e in entries if e.text.strip())
            self.lbl_status.setText(f"Đã lưu thành công {n_written} dòng vào: {out}")
            ans = QMessageBox.question(
                self,
                "Xuất .SRT thành công",
                f"Đã lưu {n_written} dòng phụ đề tại:\n{out}\n\nBạn có muốn mở thư mục chứa file không?",
            )
            if ans == QMessageBox.StandardButton.Yes and os.name == "nt":
                os.startfile(str(out.parent))  # type: ignore[attr-defined]
        except Exception as exc:
            QMessageBox.critical(self, "Lỗi lưu file .SRT", str(exc))

    def _table_signature(self) -> list[tuple[int, int, str]]:
        return [(e.start_ms, e.end_ms, e.text) for e in self.sub_table.get_entries()]

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if (
            not self._close_after_worker
            and self.sub_table.rowCount() > 0
            and self._table_signature() != self._exported_rows
        ):
            ans = QMessageBox.question(
                self,
                "Thoát ứng dụng",
                f"Bảng còn {self.sub_table.rowCount()} dòng phụ đề chưa xuất .SRT (hoặc đã sửa sau khi xuất).\n"
                f"Thoát bây giờ sẽ mất các dòng này. Vẫn thoát?",
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._stop_preview_playback()
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.request_cancel()
            if not worker.wait(4000):
                # Never destroy a running QThread (Qt aborts the process). Keep the window open,
                # and close automatically once the worker finishes its current OCR step / model download.
                event.ignore()
                self.btn_stop.setEnabled(False)
                self.lbl_status.setText("Đang dừng tiến trình quét — ứng dụng sẽ tự đóng ngay khi dừng xong...")
                if not self._close_after_worker:
                    self._close_after_worker = True
                    worker.finished.connect(self.close, Qt.ConnectionType.QueuedConnection)
                return
        if self._preview_cap is not None:
            self._preview_cap.release()
            self._preview_cap = None
        event.accept()

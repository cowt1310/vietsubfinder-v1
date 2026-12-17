"""Interactive Offline + AI Subtitle Cleaner dialog with diff preview and multi-key rotation."""

from __future__ import annotations

import traceback
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vsf_core.ai_cleaner import (
    DEFAULT_GEMINI_MODELS,
    AICleanerConfig,
    list_available_models,
    load_cleaner_settings,
    parse_api_keys,
    save_cleaner_settings,
)
from vsf_core.cleaner import (
    DEFAULT_WATERMARK_KEYWORDS,
    CleanChange,
    CleanOptions,
    CleanReport,
    clean_subtitles_offline,
)
from vsf_core.models import ROIBox, SubtitleEntry, ms_to_display_time
from vsf_core.vision_cleaner import is_suspect_for_vision, proofread_subtitles_with_hybrid_vision


class FetchModelsWorker(QThread):
    """Fetch available models from Gemini / Ollama off the UI thread."""

    modelsFetched = Signal(list)
    fetchFailed = Signal(str)

    def __init__(self, config: AICleanerConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config

    def run(self) -> None:
        try:
            models = list_available_models(self.config)
            self.modelsFetched.emit(models)
        except Exception as exc:
            self.fetchFailed.emit(str(exc))


class AICleanerWorker(QThread):
    """Run optional offline pre-clean + batched Hybrid AI Vision / Text proofreading in background."""

    progressUpdated = Signal(int, int, str)
    completed = Signal(object)  # Emits CleanReport
    failed = Signal(str)

    def __init__(
        self,
        entries: list[SubtitleEntry],
        ai_config: AICleanerConfig,
        offline_opts: CleanOptions | None,
        ai_mode: str = "hybrid",
        polish_rest_with_text: bool = True,
        video_path: str | None = None,
        roi: ROIBox | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.entries = entries
        self.ai_config = ai_config
        self.offline_opts = offline_opts
        self.ai_mode = ai_mode
        self.polish_rest_with_text = polish_rest_with_text
        self.video_path = video_path
        self.roi = roi
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        try:
            working_entries = self.entries
            offline_removed = 0
            offline_merged = 0
            offline_changes: list[CleanChange] = []

            has_visual_source = bool(self.video_path) or any(e.crop_jpeg is not None for e in self.entries)

            if self.offline_opts is not None:
                self.progressUpdated.emit(0, 1, "Đang chạy lọc Offline bước 1...")
                # In Vision mode with RGB crops or video available, keep garbled lines so Vision can rescue them!
                if self.ai_mode in ("hybrid", "vision_all") and has_visual_source:
                    self.offline_opts.preserve_gibberish_for_vision = True
                off_report = clean_subtitles_offline(self.entries, self.offline_opts)
                working_entries = off_report.entries
                offline_removed = off_report.removed_count
                offline_merged = off_report.merged_count
                offline_changes = [c for c in off_report.changes if c.action in ("removed", "merged")]

            if self._cancelled:
                self.completed.emit(
                    CleanReport(
                        entries=working_entries,
                        changes=offline_changes,
                        removed_count=offline_removed,
                        merged_count=offline_merged,
                        kept_count=len(working_entries),
                        warnings=["Đã hủy trước khi gọi AI."],
                    )
                )
                return

            ai_report = proofread_subtitles_with_hybrid_vision(
                entries=working_entries,
                config=self.ai_config,
                mode=self.ai_mode,
                polish_rest_with_text=self.polish_rest_with_text,
                video_path=self.video_path,
                roi=self.roi,
                progress_cb=lambda cur, tot, msg: self.progressUpdated.emit(cur, tot, msg),
                should_cancel=self.is_cancelled,
            )

            # Combine offline removals/merges with AI edits for unified diff preview
            combined_changes = offline_changes + ai_report.changes
            combined_changes.sort(key=lambda c: (c.start_ms, c.end_ms))

            merged_report = CleanReport(
                entries=ai_report.entries,
                changes=combined_changes,
                removed_count=offline_removed + ai_report.removed_count,
                merged_count=offline_merged + ai_report.merged_count,
                edited_count=ai_report.edited_count,
                kept_count=len(ai_report.entries),
                warnings=ai_report.warnings,
                used_model=ai_report.used_model,
            )
            self.completed.emit(merged_report)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class SubtitleCleanerDialog(QDialog):
    """Two-stage Offline + AI subtitle cleaning studio with live diff preview."""

    def __init__(
        self,
        entries: list[SubtitleEntry],
        language_hint: str = "Tiếng Việt",
        video_path: str | None = None,
        roi: ROIBox | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("✨ Lọc Rác & Chuẩn Hóa Phụ Đề (Offline + AI Vision)")
        self.resize(1080, 760)
        self.setModal(True)

        self._orig_entries = entries
        self._language_hint = language_hint
        self._video_path = video_path
        self._roi = roi
        self._last_report: CleanReport | None = None
        self._ai_worker: AICleanerWorker | None = None
        self._models_worker: FetchModelsWorker | None = None
        self._stored_keys_raw: str = ""
        self._keys_visible: bool = False

        self._build_ui()
        self._load_saved_settings()
        # Run instant offline preview automatically on open so user immediately sees value!
        if self._orig_entries:
            self.on_run_offline()

    @property
    def cleaned_entries(self) -> list[SubtitleEntry]:
        if self._last_report is not None:
            return self._last_report.entries
        return self._orig_entries

    @property
    def last_report(self) -> CleanReport | None:
        return self._last_report

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Top 2-column configuration panels (Offline | AI)
        top_row = QHBoxLayout()
        top_row.setSpacing(14)

        # --- Card 1: Offline Smart Cleaner ---
        off_card = QFrame()
        off_card.setObjectName("Card")
        off_layout = QVBoxLayout(off_card)
        off_layout.setContentsMargins(14, 12, 14, 12)
        off_layout.setSpacing(10)

        lbl_off = QLabel("🧹 Tầng 1: Lọc Rác Offline (Tức thì, không cần mạng)")
        lbl_off.setObjectName("SectionTitle")
        off_layout.addWidget(lbl_off)

        self.chk_remove_gibberish = QCheckBox("Xóa dòng rác loạn ký tự / lỗi OCR nặng")
        self.chk_remove_gibberish.setChecked(True)
        off_layout.addWidget(self.chk_remove_gibberish)

        merge_row = QHBoxLayout()
        merge_row.setSpacing(8)
        self.chk_merge_dups = QCheckBox("Gộp câu trùng bị tách đoạn (chọn bản sạch nhất)")
        self.chk_merge_dups.setChecked(True)
        self.spin_merge_gap = QSpinBox()
        self.spin_merge_gap.setRange(200, 3000)
        self.spin_merge_gap.setSingleStep(100)
        self.spin_merge_gap.setValue(1500)
        self.spin_merge_gap.setSuffix(" ms")
        self.spin_merge_gap.setFixedWidth(96)
        merge_row.addWidget(self.chk_merge_dups, 1)
        merge_row.addWidget(self.spin_merge_gap)
        off_layout.addLayout(merge_row)

        self.chk_strip_noise = QCheckBox('Dọn ký tự nhiễu bề mặt (_, /, -, " thừa)')
        self.chk_strip_noise.setChecked(True)
        off_layout.addWidget(self.chk_strip_noise)

        self.chk_remove_wm = QCheckBox("Xóa dòng chứa từ khóa Watermark (ngăn cách bởi dấu phẩy):")
        self.chk_remove_wm.setChecked(True)
        off_layout.addWidget(self.chk_remove_wm)

        self.txt_watermarks = QLineEdit(", ".join(DEFAULT_WATERMARK_KEYWORDS))
        self.txt_watermarks.setPlaceholderText("Ví dụ: hhpanda.me, vietsub bởi, subteam")
        off_layout.addWidget(self.txt_watermarks)

        off_layout.addStretch(1)

        self.btn_run_offline = QPushButton("⚡ Chạy Lọc Offline && Xem trước")
        self.btn_run_offline.setObjectName("PrimaryBtn")
        self.btn_run_offline.clicked.connect(self.on_run_offline)
        off_layout.addWidget(self.btn_run_offline)

        # --- Card 2: Optional AI Proofreader ---
        ai_card = QFrame()
        ai_card.setObjectName("Card")
        ai_layout = QVBoxLayout(ai_card)
        ai_layout.setContentsMargins(14, 12, 14, 12)
        ai_layout.setSpacing(8)

        lbl_ai = QLabel("🤖 Tầng 2: AI Vision & Chuẩn Hóa Tiếng Việt")
        lbl_ai.setObjectName("SectionTitle")
        ai_layout.addWidget(lbl_ai)

        ai_grid = QGridLayout()
        ai_grid.setHorizontalSpacing(10)
        ai_grid.setVerticalSpacing(8)

        ai_grid.addWidget(QLabel("Nhà cung cấp:"), 0, 0)
        self.combo_provider = QComboBox()
        self.combo_provider.addItem("Google Gemini API (AI Studio)", "gemini")
        self.combo_provider.addItem("Ollama Local / OpenAI-Compatible", "openai_compatible")
        self.combo_provider.currentIndexChanged.connect(self._on_provider_changed)
        ai_grid.addWidget(self.combo_provider, 0, 1, 1, 2)

        self.lbl_base_url = QLabel("Endpoint URL:")
        self.txt_base_url = QLineEdit("http://localhost:11434/v1")
        self.txt_base_url.setPlaceholderText("http://localhost:11434/v1")
        ai_grid.addWidget(self.lbl_base_url, 1, 0)
        ai_grid.addWidget(self.txt_base_url, 1, 1, 1, 2)

        ai_grid.addWidget(QLabel("Model AI:"), 2, 0)
        self.combo_model = QComboBox()
        self.combo_model.setEditable(True)
        self.combo_model.setMinimumWidth(190)
        self.combo_model.setMaxVisibleItems(14)
        self.combo_model.setToolTip(
            "Bấm mũi tên ▼ bên phải để chọn model thủ công từ danh sách, hoặc gõ trực tiếp tên model bất kỳ."
        )
        for m in DEFAULT_GEMINI_MODELS:
            self.combo_model.addItem(m)
        self.combo_model.setCurrentText(DEFAULT_GEMINI_MODELS[0])
        self.btn_fetch_models = QPushButton("🔄 Tải model")
        self.btn_fetch_models.setToolTip("Lấy danh sách model Pro/Flash trực tiếp từ API Key của bạn")
        self.btn_fetch_models.clicked.connect(self.on_fetch_models)
        ai_grid.addWidget(self.combo_model, 2, 1)
        ai_grid.addWidget(self.btn_fetch_models, 2, 2)

        ai_grid.addWidget(QLabel("Chế độ AI:"), 3, 0)
        self.combo_ai_mode = QComboBox()
        self.combo_ai_mode.addItem("👁 Hybrid Vision (Khuyên dùng — cứu câu mờ/lỗi từ ảnh gốc)", "hybrid")
        self.combo_ai_mode.addItem("👁 AI Vision Toàn bộ (đọc ảnh gốc 100% câu)", "vision_all")
        self.combo_ai_mode.addItem("📝 Chỉ AI Văn bản (nhanh, không gửi ảnh)", "text_only")
        self.combo_ai_mode.currentIndexChanged.connect(self._on_ai_mode_changed)
        ai_grid.addWidget(self.combo_ai_mode, 3, 1, 1, 2)

        ai_layout.addLayout(ai_grid)

        key_header = QHBoxLayout()
        key_header.setSpacing(8)
        self.lbl_keys_hint = QLabel("API Key (dán 1 hoặc nhiều key, mỗi dòng 1 key — tự xoay vòng):")
        self.lbl_keys_hint.setObjectName("MutedLabel")
        self.btn_toggle_keys = QPushButton("👁 Hiện / Sửa Key")
        self.btn_toggle_keys.setMinimumHeight(28)
        self.btn_toggle_keys.clicked.connect(self._on_toggle_keys_visibility)
        key_header.addWidget(self.lbl_keys_hint, 1)
        key_header.addWidget(self.btn_toggle_keys)
        ai_layout.addLayout(key_header)

        self.txt_keys_masked = QLineEdit()
        self.txt_keys_masked.setReadOnly(True)
        self.txt_keys_masked.setPlaceholderText("Chưa có API Key — bấm 'Hiện / Sửa Key' để dán Key vào")
        ai_layout.addWidget(self.txt_keys_masked)

        self.txt_keys_edit = QPlainTextEdit()
        self.txt_keys_edit.setMaximumHeight(64)
        self.txt_keys_edit.setPlaceholderText("AIzaSy... (có thể dán nhiều Key, mỗi dòng 1 Key)")
        self.txt_keys_edit.textChanged.connect(self._on_keys_edited)
        self.txt_keys_edit.setVisible(False)
        ai_layout.addWidget(self.txt_keys_edit)

        self.chk_pre_offline = QCheckBox("Chạy Lọc Offline trước khi gửi AI (tiết kiệm token && sạch hơn)")
        self.chk_pre_offline.setChecked(True)
        ai_layout.addWidget(self.chk_pre_offline)

        self.chk_polish_text = QCheckBox("Soát nốt lỗi sai dấu ở các câu rõ bằng AI văn bản")
        self.chk_polish_text.setChecked(True)
        self.chk_polish_text.setToolTip(
            "Bật để sạch 99% (tốn thêm ~1-5 lượt gọi text). Tắt nếu làm phim dài muốn tiết kiệm quota tối đa."
        )
        ai_layout.addWidget(self.chk_polish_text)

        self.lbl_vision_info = QLabel("")
        self.lbl_vision_info.setObjectName("MutedLabel")
        self.lbl_vision_info.setWordWrap(True)
        ai_layout.addWidget(self.lbl_vision_info)

        ai_btn_row = QHBoxLayout()
        ai_btn_row.setSpacing(8)
        self.btn_run_ai = QPushButton("🤖 Chạy AI Chuẩn Hóa")
        self.btn_run_ai.setObjectName("StartBtn")
        self.btn_run_ai.clicked.connect(self.on_run_ai)
        self.btn_stop_ai = QPushButton("⏹ Dừng")
        self.btn_stop_ai.setObjectName("DangerBtn")
        self.btn_stop_ai.setEnabled(False)
        self.btn_stop_ai.clicked.connect(self.on_stop_ai)
        ai_btn_row.addWidget(self.btn_run_ai, 1)
        ai_btn_row.addWidget(self.btn_stop_ai)
        ai_layout.addLayout(ai_btn_row)

        self.ai_progress = QProgressBar()
        self.ai_progress.setRange(0, 100)
        self.ai_progress.setValue(0)
        self.ai_progress.setFormat("Sẵn sàng")
        self.ai_progress.setVisible(False)
        ai_layout.addWidget(self.ai_progress)

        top_row.addWidget(off_card, 10)
        top_row.addWidget(ai_card, 11)
        root.addLayout(top_row)

        # --- Middle Card: Diff Preview Table ---
        preview_card = QFrame()
        preview_card.setObjectName("Card")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(14, 12, 14, 12)
        preview_layout.setSpacing(8)

        prev_hdr = QHBoxLayout()
        self.lbl_summary = QLabel(f"📊 Tổng phụ đề hiện tại: {len(self._orig_entries)} dòng")
        self.lbl_summary.setObjectName("SectionTitle")
        self.chk_only_changed = QCheckBox("Chỉ hiện các dòng có thay đổi")
        self.chk_only_changed.setChecked(True)
        self.chk_only_changed.toggled.connect(self._refresh_preview_table)
        prev_hdr.addWidget(self.lbl_summary, 1)
        prev_hdr.addWidget(self.chk_only_changed)
        preview_layout.addLayout(prev_hdr)

        self.lbl_warning = QLabel("")
        self.lbl_warning.setStyleSheet("color: #fbbf24; font-size: 12px;")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setVisible(False)
        preview_layout.addWidget(self.lbl_warning)

        self.preview_table = QTableWidget(0, 4)
        self.preview_table.setHorizontalHeaderLabels(["Thời gian", "Trạng thái", "Trước khi lọc", "Sau khi lọc"])
        self.preview_table.verticalHeader().setVisible(False)
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.preview_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)

        hdr = self.preview_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.preview_table.setColumnWidth(0, 102)
        self.preview_table.setColumnWidth(1, 130)
        preview_layout.addWidget(self.preview_table, 1)

        root.addWidget(preview_card, 1)

        # --- Bottom Footer Row ---
        footer = QHBoxLayout()
        footer.setSpacing(10)
        lbl_privacy = QLabel("🔐 API Key được lưu riêng tại %APPDATA%\\VideoSubFinderModern (không bao giờ lưu vào thư mục Git).")
        lbl_privacy.setObjectName("MutedLabel")

        self.btn_apply = QPushButton("✅ Áp dụng vào bảng chính")
        self.btn_apply.setObjectName("StartBtn")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._on_apply)

        self.btn_cancel = QPushButton("Đóng")
        self.btn_cancel.clicked.connect(self.reject)

        footer.addWidget(lbl_privacy, 1)
        footer.addWidget(self.btn_cancel)
        footer.addWidget(self.btn_apply)
        root.addLayout(footer)

        self._on_provider_changed()
        self._on_ai_mode_changed()

    # ------------------------------------------------------------------
    # Settings Load / Save & Key Masking
    # ------------------------------------------------------------------
    def _load_saved_settings(self) -> None:
        data = load_cleaner_settings()
        if not data:
            self._update_masked_key_display()
            return

        wm = data.get("watermark_keywords")
        if isinstance(wm, list):
            self.txt_watermarks.setText(", ".join(str(x) for x in wm))
        if isinstance(data.get("max_merge_gap_ms"), int):
            self.spin_merge_gap.setValue(int(data["max_merge_gap_ms"]))

        provider = str(data.get("provider", "gemini"))
        idx = self.combo_provider.findData(provider)
        if idx >= 0:
            self.combo_provider.setCurrentIndex(idx)

        if data.get("base_url"):
            self.txt_base_url.setText(str(data["base_url"]))
        if data.get("model"):
            self.combo_model.setCurrentText(str(data["model"]))

        ai_mode = str(data.get("ai_mode", "hybrid"))
        m_idx = self.combo_ai_mode.findData(ai_mode)
        if m_idx >= 0:
            self.combo_ai_mode.setCurrentIndex(m_idx)
        if isinstance(data.get("polish_rest_with_text"), bool):
            self.chk_polish_text.setChecked(bool(data["polish_rest_with_text"]))

        raw_keys = str(data.get("api_keys_text", ""))
        self._stored_keys_raw = raw_keys
        self.txt_keys_edit.blockSignals(True)
        self.txt_keys_edit.setPlainText(raw_keys)
        self.txt_keys_edit.blockSignals(False)
        self._update_masked_key_display()
        self._on_provider_changed()
        self._on_ai_mode_changed()

    def _persist_current_settings(self) -> None:
        wm_list = [w.strip() for w in self.txt_watermarks.text().split(",") if w.strip()]
        save_cleaner_settings(
            {
                "provider": str(self.combo_provider.currentData()),
                "base_url": self.txt_base_url.text().strip(),
                "model": self.combo_model.currentText().strip(),
                "ai_mode": str(self.combo_ai_mode.currentData()),
                "polish_rest_with_text": bool(self.chk_polish_text.isChecked()),
                "api_keys_text": self._stored_keys_raw,
                "watermark_keywords": wm_list,
                "max_merge_gap_ms": int(self.spin_merge_gap.value()),
            }
        )

    def _on_keys_edited(self) -> None:
        self._stored_keys_raw = self.txt_keys_edit.toPlainText()
        self._update_masked_key_display()

    def _update_masked_key_display(self) -> None:
        keys = parse_api_keys(self._stored_keys_raw)
        if not keys:
            self.txt_keys_masked.setText("")
        else:
            previews = [f"{k[:6]}••••{k[-4:]}" if len(k) > 12 else "••••••••" for k in keys[:3]]
            extra = f" (+{len(keys) - 3})" if len(keys) > 3 else ""
            self.txt_keys_masked.setText(f"🔒 Đã nạp {len(keys)} Key: {', '.join(previews)}{extra}")

    def _on_toggle_keys_visibility(self) -> None:
        self._keys_visible = not self._keys_visible
        self.txt_keys_edit.setVisible(self._keys_visible)
        self.txt_keys_masked.setVisible(not self._keys_visible)
        self.btn_toggle_keys.setText("🙈 Ẩn Key" if self._keys_visible else "👁 Hiện / Sửa Key")
        if self._keys_visible:
            self.txt_keys_edit.setFocus()

    def _on_provider_changed(self) -> None:
        is_gemini = self.combo_provider.currentData() == "gemini"
        self.lbl_base_url.setVisible(not is_gemini)
        self.txt_base_url.setVisible(not is_gemini)
        if is_gemini and self.combo_model.currentText().strip() in ("", "qwen2.5:7b"):
            self.combo_model.setCurrentText(DEFAULT_GEMINI_MODELS[0])
        elif not is_gemini and self.combo_model.currentText().strip().startswith("gemini-"):
            self.combo_model.setCurrentText("qwen2.5:7b")

    def _on_ai_mode_changed(self) -> None:
        mode = str(self.combo_ai_mode.currentData() or "hybrid")
        self.chk_polish_text.setVisible(mode == "hybrid")
        if mode == "text_only":
            self.lbl_vision_info.setVisible(False)
            return

        total = len(self._orig_entries)
        with_crops = sum(1 for e in self._orig_entries if e.crop_jpeg is not None)
        suspects = sum(1 for e in self._orig_entries if is_suspect_for_vision(e))
        est_sheets = max(1, (suspects + 15) // 16) if suspects else 0
        all_sheets = max(1, (total + 15) // 16) if total else 0

        if with_crops > 0:
            if mode == "hybrid":
                self.lbl_vision_info.setText(
                    f"📷 Đã có ảnh màu gốc trong RAM ({with_crops}/{total} dòng) — ước tính gửi {suspects} câu mờ/lỗi (~{est_sheets} tấm ảnh ghép)."
                )
            else:
                self.lbl_vision_info.setText(
                    f"📷 Đã có ảnh màu gốc trong RAM ({with_crops}/{total} dòng) — chế độ Toàn bộ sẽ gửi ~{all_sheets} tấm ảnh ghép."
                )
        elif self._video_path:
            self.lbl_vision_info.setText(
                f"🎞 File video đang mở: app sẽ tự cắt ảnh màu gốc trực tiếp từ video cho {suspects if mode == 'hybrid' else total} dòng cần Vision đọc lại."
            )
        else:
            self.lbl_vision_info.setText(
                "ℹ️ Chưa có ảnh màu gốc (chưa mở video gốc) — khi chạy sẽ tự chuyển về AI Văn bản."
            )
        self.lbl_vision_info.setVisible(True)

    # ------------------------------------------------------------------
    # Build Configs & Actions
    # ------------------------------------------------------------------
    def _build_offline_options(self) -> CleanOptions:
        wm_list = [w.strip() for w in self.txt_watermarks.text().split(",") if w.strip()]
        return CleanOptions(
            remove_watermarks=self.chk_remove_wm.isChecked(),
            watermark_keywords=wm_list,
            remove_gibberish=self.chk_remove_gibberish.isChecked(),
            strip_noise_chars=self.chk_strip_noise.isChecked(),
            merge_duplicates=self.chk_merge_dups.isChecked(),
            max_merge_gap_ms=int(self.spin_merge_gap.value()),
        )

    def _build_ai_config(self) -> AICleanerConfig:
        return AICleanerConfig(
            provider=str(self.combo_provider.currentData()),
            api_keys=parse_api_keys(self._stored_keys_raw),
            model=self.combo_model.currentText().strip() or DEFAULT_GEMINI_MODELS[0],
            base_url=self.txt_base_url.text().strip() or "http://localhost:11434/v1",
            language_hint=self._language_hint,
        )

    def on_run_offline(self) -> None:
        self._persist_current_settings()
        report = clean_subtitles_offline(self._orig_entries, self._build_offline_options())
        self._apply_report_preview(report)

    def on_fetch_models(self) -> None:
        cfg = self._build_ai_config()
        if cfg.provider == "gemini" and not cfg.api_keys:
            QMessageBox.warning(
                self,
                "Thiếu API Key",
                "Hãy bấm '👁 Hiện / Sửa Key' để dán ít nhất 1 Gemini API Key trước khi tải danh sách model.",
            )
            return
        self._persist_current_settings()
        self.btn_fetch_models.setEnabled(False)
        self.btn_fetch_models.setText("⏳ Đang tải...")
        self._models_worker = FetchModelsWorker(cfg, self)
        self._models_worker.modelsFetched.connect(self._on_models_fetched)
        self._models_worker.fetchFailed.connect(self._on_models_fetch_failed)
        self._models_worker.start()

    def _on_models_fetched(self, models: list[str]) -> None:
        self.btn_fetch_models.setEnabled(True)
        self.btn_fetch_models.setText("🔄 Tải model")
        if models:
            self.combo_model.clear()
            for m in models:
                self.combo_model.addItem(m)
            self.combo_model.setCurrentIndex(0)
            QMessageBox.information(
                self,
                "Đã tải danh sách model",
                f"Tìm thấy {len(models)} model khả dụng.\n"
                f"Đã chọn sẵn model mới nhất: {models[0]}\n"
                f"(Bạn có thể mở danh sách xổ xuống để đổi sang model khác như Pro / Flash).",
            )
        else:
            QMessageBox.information(self, "Danh sách trống", "Không tìm thấy model nào từ endpoint này.")

    def _on_models_fetch_failed(self, err: str) -> None:
        self.btn_fetch_models.setEnabled(True)
        self.btn_fetch_models.setText("🔄 Tải model")
        QMessageBox.warning(self, "Không tải được danh sách model", err)

    def on_run_ai(self) -> None:
        if self._ai_worker is not None and self._ai_worker.isRunning():
            return
        cfg = self._build_ai_config()
        if cfg.provider == "gemini" and not cfg.api_keys:
            QMessageBox.warning(
                self,
                "Chưa có Gemini API Key",
                "Hãy bấm '👁 Hiện / Sửa Key' để dán Gemini API Key (tạo miễn phí tại aistudio.google.com/apikey), "
                "hoặc chọn 'Ollama Local' nếu bạn chạy model trên máy.",
            )
            return

        self._persist_current_settings()
        off_opts = self._build_offline_options() if self.chk_pre_offline.isChecked() else None

        self.btn_run_ai.setEnabled(False)
        self.btn_run_offline.setEnabled(False)
        self.btn_apply.setEnabled(False)
        self.btn_stop_ai.setEnabled(True)
        self.ai_progress.setVisible(True)
        self.ai_progress.setValue(0)
        self.ai_progress.setFormat("Đang kết nối AI...")

        ai_mode = str(self.combo_ai_mode.currentData() or "hybrid")
        self._ai_worker = AICleanerWorker(
            self._orig_entries,
            cfg,
            off_opts,
            ai_mode=ai_mode,
            polish_rest_with_text=self.chk_polish_text.isChecked(),
            video_path=self._video_path,
            roi=self._roi,
            parent=self,
        )
        self._ai_worker.progressUpdated.connect(self._on_ai_progress)
        self._ai_worker.completed.connect(self._on_ai_completed)
        self._ai_worker.failed.connect(self._on_ai_failed)
        self._ai_worker.start()

    def on_stop_ai(self) -> None:
        if self._ai_worker is not None:
            self.btn_stop_ai.setEnabled(False)
            self.ai_progress.setFormat("Đang dừng...")
            self._ai_worker.request_cancel()

    def _on_ai_progress(self, cur: int, total: int, msg: str) -> None:
        pct = int(round((cur / max(1, total)) * 100))
        self.ai_progress.setValue(pct)
        self.ai_progress.setFormat(msg)

    def _on_ai_completed(self, report: CleanReport) -> None:
        self._reset_ai_buttons()
        self.ai_progress.setValue(100)
        # If AI auto-switched from a retired model to Google's recommended model, persist it for next time!
        if report.used_model and report.used_model != self.combo_model.currentText().strip():
            if self.combo_model.findText(report.used_model) < 0:
                self.combo_model.insertItem(0, report.used_model)
            self.combo_model.setCurrentText(report.used_model)
            self._persist_current_settings()

        real_errors = [w for w in report.warnings if not w.startswith("ℹ️")]
        if real_errors and report.edited_count == 0 and report.removed_count == 0:
            self.ai_progress.setFormat("⚠️ Lỗi khi gọi AI — xem cảnh báo bên dưới")
        elif real_errors:
            self.ai_progress.setFormat("⚠️ Hoàn tất nhưng có một số lô lỗi")
        else:
            model_tag = f" ({report.used_model})" if report.used_model else ""
            self.ai_progress.setFormat(f"✅ Hoàn tất AI chuẩn hóa{model_tag}!")
        self._apply_report_preview(report)

    def _on_ai_failed(self, err: str) -> None:
        self._reset_ai_buttons()
        self.ai_progress.setFormat("❌ Lỗi gọi AI")
        QMessageBox.critical(self, "Lỗi AI Chuẩn hóa", err)

    def _reset_ai_buttons(self) -> None:
        if self._ai_worker is not None:
            self._ai_worker.wait(3000)
            self._ai_worker.deleteLater()
            self._ai_worker = None
        self.btn_run_ai.setEnabled(True)
        self.btn_run_offline.setEnabled(True)
        self.btn_stop_ai.setEnabled(False)

    # ------------------------------------------------------------------
    # Diff Preview Rendering
    # ------------------------------------------------------------------
    def _apply_report_preview(self, report: CleanReport) -> None:
        self._last_report = report
        self.btn_apply.setEnabled(True)
        self.lbl_summary.setText(
            f"📊 Xem trước: {len(self._orig_entries)} ➔ {len(report.entries)} dòng   |   "
            f"🗑 Xóa: {report.removed_count}   |   🔗 Gộp: {report.merged_count}   |   ✨ Sửa: {report.edited_count}"
        )
        if report.warnings:
            self.lbl_warning.setText("⚠️ " + " | ".join(report.warnings))
            self.lbl_warning.setVisible(True)
        else:
            self.lbl_warning.setVisible(False)
        self._refresh_preview_table()

    def _refresh_preview_table(self) -> None:
        self.preview_table.setRowCount(0)
        if self._last_report is None:
            return

        only_changed = self.chk_only_changed.isChecked()
        rows_to_show = [
            c for c in self._last_report.changes if (not only_changed) or c.action != "keep"
        ]

        badge_map = {
            "removed": ("🗑 Xóa", QColor("#f87171")),
            "merged": ("🔗 Gộp", QColor("#fbbf24")),
            "edited": ("✨ Sửa", QColor("#38bdf8")),
            "keep": ("✓ Giữ", QColor("#94a3b8")),
        }

        for r_idx, ch in enumerate(rows_to_show):
            self.preview_table.insertRow(r_idx)
            ts_item = QTableWidgetItem(ms_to_display_time(ch.start_ms))
            ts_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            if ch.reason.startswith("👁") and ch.action == "edited":
                label, color = ("👁 Vision sửa", QColor("#c084fc"))
            elif ch.reason.startswith("👁") and ch.action == "removed":
                label, color = ("👁 Vision xóa", QColor("#f87171"))
            else:
                label, color = badge_map.get(ch.action, (ch.action, QColor("#e2e8f0")))
            status_text = f"{label}" + (
                f" ({ch.reason})" if ch.reason and ch.action == "removed" and not ch.reason.startswith("👁") else ""
            )
            st_item = QTableWidgetItem(status_text)
            st_item.setForeground(color)
            st_item.setToolTip(ch.reason)

            before_item = QTableWidgetItem(ch.before_text)
            after_item = QTableWidgetItem(ch.after_text if ch.after_text else "— (Đã xóa) —")
            if ch.action == "removed":
                after_item.setForeground(QColor("#64748b"))
            elif ch.action in ("edited", "merged"):
                after_item.setForeground(QColor("#4ade80"))

            self.preview_table.setItem(r_idx, 0, ts_item)
            self.preview_table.setItem(r_idx, 1, st_item)
            self.preview_table.setItem(r_idx, 2, before_item)
            self.preview_table.setItem(r_idx, 3, after_item)

    def _on_apply(self) -> None:
        self._persist_current_settings()
        self.accept()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._ai_worker is not None and self._ai_worker.isRunning():
            self._ai_worker.request_cancel()
            self._ai_worker.wait(3000)
        if self._models_worker is not None and self._models_worker.isRunning():
            self._models_worker.wait(2000)
        event.accept()


"""Cinema Carbon Studio design system (UI/UX Pro Max — Dark OLED + Electric Indigo + Emerald)."""

from __future__ import annotations

from vsf_ui.icons import ensure_qss_svg_asset

# Semantic design tokens (single source of truth across all screens & dialogs)
TOKENS: dict[str, str] = {
    "bg_canvas": "#09090B",        # True OLED Zinc-950 canvas
    "bg_chrome": "#0C0D12",        # Header / footer chrome bar
    "bg_surface": "#111217",       # Elevated panel / card surface
    "bg_elevated": "#181A22",      # Controls, inputs, secondary buttons
    "bg_hover": "#20232E",         # Hover elevation
    "bg_pressed": "#14161D",       # Pressed state
    "border_subtle": "#1E202B",    # Hairline panel dividers
    "border_default": "#2A2D3C",   # Control borders
    "border_hover": "#3F455C",     # Interactive border hover
    "text_primary": "#F4F4F5",     # >= 15:1 contrast on #09090B
    "text_secondary": "#A1A1AA",   # >= 6.8:1 contrast on #111217
    "text_muted": "#71717A",       # Subtle captions / placeholders
    "accent_indigo": "#6366F1",    # AI / Studio primary brand accent
    "accent_indigo_hover": "#4F46E5",
    "accent_sky": "#38BDF8",       # Timeline / ROI / WCAG focus ring
    "accent_emerald": "#10B981",   # Start / Apply primary CTA
    "accent_emerald_hover": "#059669",
    "accent_amber": "#F59E0B",     # Merge / Warnings / Suspect highlight
    "accent_violet": "#C084FC",    # AI Vision rescued badge
    "accent_danger": "#EF4444",    # Destructive / Stop
    "accent_danger_hover": "#DC2626",
}

_CHECK_URL = ensure_qss_svg_asset("check_v2", "check", "#FFFFFF", stroke_width=2.8)
_CHEVRON_DOWN_URL = ensure_qss_svg_asset("chev_down_v2", "chevron_down", "#A1A1AA", stroke_width=2.1)
_CHEVRON_UP_URL = ensure_qss_svg_asset("chev_up_v2", "chevron_up", "#A1A1AA", stroke_width=2.1)

APP_STYLESHEET = """
/* ==================== Base & Typography ==================== */
QMainWindow, QDialog, QWidget {
    background-color: #09090B;
    color: #F4F4F5;
    font-family: "Segoe UI Variable Text", "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QToolTip {
    background-color: #181A22;
    color: #F4F4F5;
    border: 1px solid #32364A;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}

/* ==================== Chrome & Cards ==================== */
QFrame#TopBar {
    background-color: #0C0D12;
    border-bottom: 1px solid #1E202B;
}

QFrame#FooterBar {
    background-color: #0C0D12;
    border-top: 1px solid #1E202B;
}

QFrame#Card {
    background-color: #111217;
    border: 1px solid #1F212D;
    border-radius: 12px;
}

QFrame#SubCard {
    background-color: #15171F;
    border: 1px solid #232634;
    border-radius: 10px;
}

QFrame#WarningBanner {
    background-color: #1F190D;
    border: 1px solid #634312;
    border-radius: 8px;
}

/* ==================== Labels & Badges ==================== */
QLabel {
    background-color: transparent;
}

QLabel#AppTitle {
    font-size: 16px;
    font-weight: 700;
    color: #FAFAFA;
    letter-spacing: -0.2px;
}

QLabel#BrandTag {
    background-color: #1E1B4B;
    color: #A5B4FC;
    border: 1px solid #3730A3;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

QLabel#SectionTitle {
    font-size: 13px;
    font-weight: 600;
    color: #F4F4F5;
}

QLabel#MicroHeader {
    font-size: 11px;
    font-weight: 700;
    color: #71717A;
    letter-spacing: 0.7px;
}

QLabel#MutedLabel {
    color: #A1A1AA;
    font-size: 12px;
}

QLabel#MonoTimeLabel {
    color: #E4E4E7;
    font-family: "Cascadia Mono", "Consolas", "JetBrains Mono", monospace;
    font-size: 12px;
    font-weight: 500;
    background-color: #161820;
    border: 1px solid #242736;
    border-radius: 6px;
    padding: 4px 10px;
}

QLabel#CountPill {
    background-color: #181A24;
    color: #A5B4FC;
    border: 1px solid #2E3248;
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 700;
}

QLabel#DeviceBadge {
    background-color: transparent;
    color: #38BDF8;
    font-size: 11px;
    font-weight: 600;
}

QFrame#DevicePill {
    background-color: #0E1B2A;
    border: 1px solid #0C4A6E;
    border-radius: 12px;
}

QFrame#Divider {
    background-color: #232634;
    max-height: 1px;
    min-height: 1px;
}

QLabel#VideoInfoPill {
    background-color: #13151C;
    color: #A1A1AA;
    border: 1px solid #202330;
    border-radius: 8px;
    padding: 5px 12px;
    font-size: 12px;
}

/* ==================== Buttons ==================== */
QPushButton {
    background-color: #181A22;
    color: #E4E4E7;
    border: 1px solid #2A2D3C;
    border-radius: 8px;
    padding: 6px 13px;
    font-weight: 600;
    min-height: 20px;
}

QPushButton:hover {
    background-color: #222532;
    border-color: #3F455C;
    color: #FFFFFF;
}

QPushButton:pressed {
    background-color: #14161D;
}

QPushButton:focus {
    border: 1.5px solid #38BDF8;
}

QPushButton:disabled {
    background-color: #121319;
    color: #52525B;
    border-color: #1D1F29;
}

/* Electric Indigo — AI & Primary Export */
QPushButton#AIBtn {
    background-color: #4F46E5;
    color: #FFFFFF;
    border: 1px solid #6366F1;
}

QPushButton#AIBtn:hover {
    background-color: #4338CA;
    border-color: #818CF8;
}

QPushButton#AIBtn:pressed {
    background-color: #3730A3;
}

QPushButton#AIBtn:disabled {
    background-color: #171826;
    color: #52525B;
    border-color: #232538;
}

/* Sky Blue — Primary Action */
QPushButton#PrimaryBtn {
    background-color: #0284C7;
    color: #FFFFFF;
    border: 1px solid #38BDF8;
}

QPushButton#PrimaryBtn:hover {
    background-color: #0369A1;
    border-color: #7DD3FC;
}

QPushButton#PrimaryBtn:disabled {
    background-color: #121822;
    color: #52525B;
    border-color: #1E293B;
}

/* Crisp Emerald — Main Start / Apply CTA */
QPushButton#StartBtn {
    background-color: #059669;
    color: #FFFFFF;
    border: 1px solid #10B981;
    font-size: 13px;
    font-weight: 700;
    padding: 8px 18px;
}

QPushButton#StartBtn:hover {
    background-color: #047857;
    border-color: #34D399;
}

QPushButton#StartBtn:pressed {
    background-color: #065F46;
}

QPushButton#StartBtn:disabled {
    background-color: #121D1A;
    color: #52525B;
    border-color: #1D2D28;
}

/* Crimson — Stop / Destructive */
QPushButton#DangerBtn {
    background-color: #B91C1C;
    color: #FFFFFF;
    border: 1px solid #EF4444;
    font-size: 13px;
    font-weight: 700;
    padding: 8px 16px;
}

QPushButton#DangerBtn:hover {
    background-color: #991B1B;
    border-color: #F87171;
}

QPushButton#DangerBtn:disabled {
    background-color: #1C1315;
    color: #52525B;
    border-color: #291B1E;
}

/* Quiet Ghost & Compact Icon Buttons (32x32 min hit area) */
QPushButton#GhostBtn {
    background-color: transparent;
    color: #A1A1AA;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 5px 10px;
    font-weight: 500;
}

QPushButton#GhostBtn:hover {
    background-color: #1B1E28;
    border-color: #2A2E3E;
    color: #F4F4F5;
}

QPushButton#GhostBtn:disabled {
    color: #3F3F46;
}

QPushButton#GhostDangerBtn {
    background-color: transparent;
    color: #A1A1AA;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 5px 10px;
    font-weight: 500;
}

QPushButton#GhostDangerBtn:hover {
    background-color: #261418;
    border-color: #5B1E27;
    color: #FCA5A5;
}

QPushButton#IconBtn {
    background-color: #181A22;
    color: #E4E4E7;
    border: 1px solid #2A2D3C;
    border-radius: 8px;
    padding: 0px;
    min-width: 32px;
    min-height: 32px;
}

QPushButton#IconBtn:hover {
    background-color: #232736;
    border-color: #38BDF8;
}

QPushButton#IconBtn:disabled {
    background-color: #121319;
    border-color: #1D1F29;
}

QPushButton#IconDangerBtn {
    background-color: #181A22;
    border: 1px solid #2A2D3C;
    border-radius: 8px;
    padding: 0px;
    min-width: 32px;
    min-height: 32px;
}

QPushButton#IconDangerBtn:hover {
    background-color: #2A1418;
    border-color: #EF4444;
}

QPushButton#IconDangerBtn:checked {
    background-color: #7F1D1D;
    border-color: #EF4444;
}

/* Floating Jump-to-Latest Pill inside SubtitleTable */
QPushButton#JumpLatestBtn {
    background-color: #4F46E5;
    color: #FFFFFF;
    border: 1.5px solid #818CF8;
    border-radius: 17px;
    padding: 0px 10px;
    font-size: 12px;
    font-weight: 700;
    min-height: 34px;
    min-width: 34px;
}

QPushButton#JumpLatestBtn:hover {
    background-color: #4338CA;
    border-color: #A5B4FC;
}

QPushButton#JumpLatestBtn:pressed {
    background-color: #3730A3;
}

/* ==================== Inputs, Combos & SpinBoxes ==================== */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background-color: #161820;
    color: #F4F4F5;
    border: 1px solid #282B3A;
    border-radius: 8px;
    padding: 6px 10px;
    selection-background-color: #4F46E5;
    selection-color: #FFFFFF;
}

QComboBox {
    padding-right: 32px;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover, QPlainTextEdit:hover {
    border-color: #3F455C;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QPlainTextEdit:focus {
    border: 1.5px solid #38BDF8;
    background-color: #191C26;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 28px;
    border-left: 1px solid #282B3A;
    border-top-right-radius: 7px;
    border-bottom-right-radius: 7px;
    background-color: #1E212D;
}

QComboBox::drop-down:hover {
    background-color: #282C3C;
}

QComboBox::down-arrow {
    image: url("__CHEVRON_DOWN_URL__");
    width: 14px;
    height: 14px;
}

QComboBox QAbstractItemView {
    background-color: #161822;
    color: #F4F4F5;
    selection-background-color: #4F46E5;
    selection-color: #FFFFFF;
    border: 1px solid #32364A;
    border-radius: 8px;
    padding: 4px;
    outline: 0;
}

QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 22px;
    border-left: 1px solid #282B3A;
    border-bottom: 1px solid #282B3A;
    border-top-right-radius: 7px;
    background-color: #1E212D;
}

QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 22px;
    border-left: 1px solid #282B3A;
    border-bottom-right-radius: 7px;
    background-color: #1E212D;
}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background-color: #2A2E3F;
}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url("__CHEVRON_UP_URL__");
    width: 11px;
    height: 11px;
}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url("__CHEVRON_DOWN_URL__");
    width: 11px;
    height: 11px;
}

/* ==================== Checkboxes with Crisp Vector Checkmark ==================== */
QCheckBox {
    background-color: transparent;
    spacing: 9px;
    color: #D4D4D8;
    font-size: 13px;
}

QCheckBox:hover {
    color: #FFFFFF;
}

QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 5px;
    border: 1.5px solid #3F455C;
    background-color: #161820;
}

QCheckBox::indicator:hover {
    border-color: #6366F1;
}

QCheckBox::indicator:checked {
    background-color: #4F46E5;
    border-color: #6366F1;
    image: url("__CHECK_URL__");
}

QCheckBox::indicator:checked:hover {
    background-color: #6366F1;
    border-color: #818CF8;
}

/* ==================== Timeline Slider ==================== */
QSlider {
    background-color: transparent;
}

QSlider::groove:horizontal {
    border: none;
    height: 5px;
    background: #232634;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6366F1, stop:1 #38BDF8);
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #FAFAFA;
    border: 2px solid #38BDF8;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #38BDF8;
    border-color: #FAFAFA;
}

/* ==================== Progress Bar ==================== */
QProgressBar {
    background-color: #161820;
    border: 1px solid #262938;
    border-radius: 7px;
    text-align: center;
    color: #FAFAFA;
    font-size: 11px;
    font-weight: 600;
    height: 20px;
}

QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #4F46E5, stop:0.55 #0EA5E9, stop:1 #10B981);
    border-radius: 6px;
}

/* ==================== Pro Data Table ==================== */
QTableWidget {
    background-color: #0D0E13;
    alternate-background-color: #12141B;
    color: #F4F4F5;
    border: 1px solid #1F212D;
    border-radius: 10px;
    gridline-color: #1A1C26;
    selection-background-color: #232548;
    selection-color: #FFFFFF;
    outline: 0;
}

QTableWidget::item {
    padding: 4px 8px;
}

QTableWidget::item:hover {
    background-color: #1A1D29;
}

QTableWidget::item:selected {
    background-color: #232548;
    color: #FFFFFF;
}

QHeaderView::section {
    background-color: #14161E;
    color: #A1A1AA;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.3px;
    padding: 8px 8px;
    border: none;
    border-bottom: 1px solid #252838;
    border-right: 1px solid #1C1E2A;
}

QHeaderView::section:last {
    border-right: none;
}

/* ==================== Sleek Slim Custom Scrollbars ==================== */
QScrollBar:vertical {
    background: transparent;
    width: 10px;
    margin: 4px 2px 4px 2px;
}

QScrollBar::handle:vertical {
    background: #2A2E3F;
    min-height: 30px;
    border-radius: 3px;
}

QScrollBar::handle:vertical:hover {
    background: #474E6B;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
    height: 0px;
}

QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 2px 4px 2px 4px;
}

QScrollBar::handle:horizontal {
    background: #2A2E3F;
    min-width: 30px;
    border-radius: 3px;
}

QScrollBar::handle:horizontal:hover {
    background: #474E6B;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: transparent;
    width: 0px;
}

/* ==================== Splitter ==================== */
QSplitter::handle {
    background-color: transparent;
    width: 8px;
}

QSplitter::handle:hover {
    background-color: #2A2F45;
    border-radius: 3px;
}
""".replace("__CHECK_URL__", _CHECK_URL).replace("__CHEVRON_DOWN_URL__", _CHEVRON_DOWN_URL).replace(
    "__CHEVRON_UP_URL__", _CHEVRON_UP_URL
)

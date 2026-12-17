"""Windows 11 Dark Modern Qt stylesheet for VideoSubFinder Modern."""

from __future__ import annotations

import base64
from pathlib import Path
import tempfile

# 24x24 anti-aliased light-slate (#cbd5e1) chevron-down PNG icon (works cleanly in dev & PyInstaller)
_CHEVRON_DOWN_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAABgAAAAYCAYAAADgdz34AAABuklEQVRIDbXBPWgUQRgG4PeDawy2csZEgiDiORldRGfBQLDSKtmIIiuI"
    "DJzaBAsRsUsjdqaQVAlBNyg4FlE3NikERbDYEXTJOMRDC4P5MdhKbK5wiynC4mXPYp6H4BnBM4JnBM8InhE8I3hG8IxQcmpo+OyDmceL"
    "reXPH2+ON0d/bf5cQ4U99b19k1OzLxuMn7g13hx99/b1KziEbUbGLsiJe5OP4CzbpQ9XLo4IVJh7tqCPDB47CefuxJ3mwrx6iAJhm3pv"
    "/8DMnHqzr2//ATjW5FrGUYgOEpVmjAcCzvrqj+/XZXx6c2N1BQVCSa0w+2T+PeOBgGNNrmUchShJVJoxHgg41uT66uXzQ+0CHEIHiUoz"
    "xgMBx5pcyzgK4SQqzRgPBBxrci3jKEQJYQeJSjPGAwHHmlzLOAoTlWaMBwKONbmWcRTiHwgVEpVmjAcCzp+trd+7enp2w7Em1zKOQnRA"
    "6EKi0ozxQKDEmlzLOAqxA0KXnr5YXDp4qMHhfPvaMpfGzhxFBUKX6r39A/enpp8fbgweb32xn27fuHZuY31tBRUI/6FWaBdqhXYBXSB4"
    "RvCM4BnBM4JnfwHSMpwZ80ScYwAAAABJRU5ErkJggg=="
)


def _ensure_chevron_icon_url() -> str:
    """Write the tiny chevron PNG once to system temp so QSS can render crisp dropdown arrows."""
    icon_path = Path(tempfile.gettempdir()) / "vsf_modern_chevron_down.png"
    try:
        if not icon_path.exists() or icon_path.stat().st_size == 0:
            icon_path.write_bytes(base64.b64decode(_CHEVRON_DOWN_PNG_B64))
    except OSError:
        return ""
    return icon_path.as_posix()


_CHEVRON_URL = _ensure_chevron_icon_url()

APP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f1117;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#Card {
    background-color: #161922;
    border: 1px solid #252a3a;
    border-radius: 10px;
}

QFrame#TopBar {
    background-color: #141720;
    border-bottom: 1px solid #252a3a;
}

QLabel#AppTitle {
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
}

QLabel#SectionTitle {
    font-size: 14px;
    font-weight: 600;
    color: #f1f5f9;
}

QLabel#MutedLabel {
    color: #94a3b8;
    font-size: 12px;
}

QLabel#DeviceBadge {
    background-color: #1e293b;
    color: #38bdf8;
    border: 1px solid #0284c7;
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
}

QPushButton {
    background-color: #212636;
    color: #e2e8f0;
    border: 1px solid #32394e;
    border-radius: 7px;
    padding: 7px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2a3146;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #1a1f2e;
}

QPushButton:disabled {
    background-color: #171a24;
    color: #475569;
    border-color: #202534;
}

QPushButton#PrimaryBtn {
    background-color: #0284c7;
    color: #ffffff;
    border: 1px solid #38bdf8;
}

QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}

QPushButton#PrimaryBtn:disabled {
    background-color: #1e293b;
    color: #64748b;
    border-color: #334155;
}

QPushButton#StartBtn {
    background-color: #059669;
    color: #ffffff;
    border: 1px solid #10b981;
    font-size: 14px;
    padding: 9px 18px;
}

QPushButton#StartBtn:hover {
    background-color: #047857;
}

QPushButton#StartBtn:disabled {
    background-color: #1e293b;
    color: #64748b;
    border-color: #334155;
}

QPushButton#DangerBtn {
    background-color: #dc2626;
    color: #ffffff;
    border: 1px solid #ef4444;
    font-size: 14px;
    padding: 9px 18px;
}

QPushButton#DangerBtn:hover {
    background-color: #b91c1c;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background-color: #1d2230;
    color: #f1f5f9;
    border: 1px solid #32394e;
    border-radius: 6px;
    padding: 5px 10px;
}

QComboBox {
    padding-right: 30px;
}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover, QPlainTextEdit:hover {
    border-color: #38bdf8;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 26px;
    border-left: 1px solid #32394e;
    border-top-right-radius: 5px;
    border-bottom-right-radius: 5px;
    background-color: #252b3d;
}

QComboBox::drop-down:hover {
    background-color: #313a52;
}

QComboBox::down-arrow {
    image: url("__CHEVRON_URL__");
    width: 14px;
    height: 14px;
}

QComboBox QAbstractItemView {
    background-color: #1d2230;
    color: #f1f5f9;
    selection-background-color: #0284c7;
    border: 1px solid #32394e;
    padding: 4px;
}

QCheckBox {
    spacing: 8px;
    color: #cbd5e1;
}

QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #1d2230;
}

QCheckBox::indicator:checked {
    background-color: #0284c7;
    border-color: #38bdf8;
}

QSlider::groove:horizontal {
    border: none;
    height: 6px;
    background: #252b3d;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #0284c7;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}

QSlider::handle:horizontal:hover {
    background: #38bdf8;
}

QProgressBar {
    background-color: #1d2230;
    border: 1px solid #2d3548;
    border-radius: 6px;
    text-align: center;
    color: #f8fafc;
    font-weight: 600;
    height: 20px;
}

QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284c7, stop:1 #10b981);
    border-radius: 5px;
}

QTableWidget {
    background-color: #12151e;
    alternate-background-color: #171b26;
    color: #e2e8f0;
    border: 1px solid #252a3a;
    border-radius: 8px;
    gridline-color: #202535;
    selection-background-color: #1e3a5f;
    selection-color: #ffffff;
}

QHeaderView::section {
    background-color: #1b202e;
    color: #94a3b8;
    font-weight: 600;
    padding: 7px 8px;
    border: none;
    border-bottom: 1px solid #2d3548;
    border-right: 1px solid #202535;
}

QSplitter::handle {
    background-color: #1e2330;
    width: 4px;
}

QSplitter::handle:hover {
    background-color: #38bdf8;
}
""".replace("__CHEVRON_URL__", _CHEVRON_URL)


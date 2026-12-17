"""Crisp vector SVG icon kit (Lucide/Phosphor 1.8px stroke style) rendered via PySide6 QtSvg."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
import tempfile

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

# Consistent 24x24 stroke-only vector paths (stroke-width=1.8, round caps & joins)
_SVG_PATHS: dict[str, str] = {
    "brand_film": (
        '<rect x="2.5" y="4" width="19" height="16" rx="3"/>'
        '<path d="M7 4v16M17 4v16M2.5 9.5h4.5M2.5 14.5h4.5M17 9.5h4.5M17 14.5h4.5"/>'
        '<path d="M10.5 10l4 2-4 2z" fill="{color}" stroke="none"/>'
    ),
    "bolt": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "cpu": (
        '<rect x="6" y="6" width="12" height="12" rx="2"/>'
        '<rect x="9.5" y="9.5" width="5" height="5" rx="0.5"/>'
        '<path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>'
    ),
    "folder_open": (
        '<path d="M3 6.5A2.5 2.5 0 0 1 5.5 4h3.9a2 2 0 0 1 1.6.8l1.2 1.6a1 1 0 0 0 .8.4h5.5A2.5 2.5 0 0 1 21 9.3V17.5a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z"/>'
    ),
    "import_file": (
        '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
        '<path d="M14 3v5h5M12 11v6M9.5 14.5 12 17l2.5-2.5"/>'
    ),
    "export_save": (
        '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
        '<path d="M14 3v5h5M12 17v-6M9.5 13.5 12 11l2.5 2.5"/>'
    ),
    "play": '<polygon points="6.5 4.5 19.5 12 6.5 19.5 6.5 4.5" fill="{color}" stroke="none"/>',
    "pause": (
        '<rect x="6" y="4.5" width="4" height="15" rx="1.2" fill="{color}" stroke="none"/>'
        '<rect x="14" y="4.5" width="4" height="15" rx="1.2" fill="{color}" stroke="none"/>'
    ),
    "stop": '<rect x="5.5" y="5.5" width="13" height="13" rx="2.5" fill="{color}" stroke="none"/>',
    "scan_start": (
        '<path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2"/>'
        '<polygon points="10 8.5 16 12 10 15.5 10 8.5" fill="{color}" stroke="none"/>'
    ),
    "trim_start": '<path d="M8 4H5v16h3M11 12h8M14 9l-3 3 3 3"/>',
    "trim_end": '<path d="M16 4h3v16h-3M13 12H5M10 9l3 3-3 3"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>',
    "sparkles": (
        '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/>'
        '<path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15z"/>'
    ),
    "eye": (
        '<path d="M2.5 12s3.5-6.5 9.5-6.5 9.5 6.5 9.5 6.5-3.5 6.5-9.5 6.5-9.5-6.5-9.5-6.5z"/>'
        '<circle cx="12" cy="12" r="2.8"/>'
    ),
    "eye_off": (
        '<path d="M9.9 5.3A9.7 9.7 0 0 1 12 5.5c6 0 9.5 6.5 9.5 6.5a16.5 16.5 0 0 1-3.3 4.1"/>'
        '<path d="M14.1 14.1a2.8 2.8 0 0 1-4.2-4.2"/>'
        '<path d="M6.2 6.2A16.5 16.5 0 0 0 2.5 12s3.5 6.5 9.5 6.5a9.4 9.4 0 0 0 4.6-1.2"/>'
        '<path d="M3 3l18 18"/>'
    ),
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "trash": (
        '<path d="M4 7h16M10 11v6M14 11v6"/>'
        '<path d="M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12"/>'
        '<path d="M9 7V4.5A1.5 1.5 0 0 1 10.5 3h3A1.5 1.5 0 0 1 15 4.5V7"/>'
    ),
    "clear_all": '<path d="M3 6h18M7 12h14M11 18h10"/><path d="M3 16l4 4M7 16l-4 4"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2"/>',
    "chevron_left": '<path d="m15 6-6 6 6 6"/>',
    "chevron_right": '<path d="m9 6 6 6-6 6"/>',
    "chevron_down": '<path d="m6 9 6 6 6-6"/>',
    "chevron_up": '<path d="m6 15 6-6 6 6"/>',
    "arrow_down": '<path d="M12 5v14M6.5 13.5 12 19l5.5-5.5"/>',
    "refresh": '<path d="M21 12a9 9 0 0 0-15.5-6.3L3 8M3 3v5h5M3 12a9 9 0 0 0 15.5 6.3L21 16M21 21v-5h-5"/>',
    "check": '<path d="M5 13l4.5 4.5L19 7.5"/>',
    "filter_clean": '<path d="M3 5h18l-7 8v5l-4 2v-7L3 5z"/>',
    "key_lock": (
        '<rect x="4" y="11" width="16" height="10" rx="2.5"/>'
        '<path d="M8 11V7a4 4 0 0 1 8 0v4"/>'
    ),
    "globe": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M3 12h18M12 3a13.5 13.5 0 0 1 0 18M12 3a13.5 13.5 0 0 0 0 18"/>'
    ),
    "upload_video": (
        '<rect x="3" y="4" width="18" height="16" rx="3"/>'
        '<path d="M12 15V9M9 11.5 12 8.5l3 3"/>'
    ),
    "sliders": (
        '<path d="M4 7h16M4 17h16"/>'
        '<circle cx="9" cy="7" r="2" fill="#111217"/>'
        '<circle cx="15" cy="17" r="2" fill="#111217"/>'
    ),
    "alert": (
        '<path d="M10.3 3.9 1.8 18.4A2 2 0 0 0 3.5 21.4h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
        '<path d="M12 9.5v4.5M12 17.5h.01"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 16v-4.5M12 8h.01"/>'
    ),
}


def _build_svg_bytes(name: str, color: str, stroke_width: float = 1.9) -> bytes:
    inner = _SVG_PATHS[name].replace("{color}", color)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
    )
    return svg.encode("utf-8")


@lru_cache(maxsize=256)
def render_svg_pixmap(name: str, color: str = "#F4F4F5", size: int = 18, stroke_width: float = 1.9) -> QPixmap:
    """Render a named SVG vector icon into a crisp 2x-supersampled QPixmap."""
    scale = 2
    px = size * scale
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(_build_svg_bytes(name, color, stroke_width)))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


@lru_cache(maxsize=256)
def get_icon(name: str, color: str = "#E4E4E7", size: int = 16, stroke_width: float = 1.9) -> QIcon:
    """Return a theme-tinted crisp vector QIcon."""
    icon = QIcon()
    icon.addPixmap(render_svg_pixmap(name, color, size, stroke_width), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(render_svg_pixmap(name, "#52525B", size, stroke_width), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def ensure_qss_svg_asset(filename: str, icon_name: str, color: str, stroke_width: float = 2.2) -> str:
    """Write a tiny SVG file to system temp for QSS `image: url(...)` rules (checkbox checkmarks, arrows)."""
    asset_path = Path(tempfile.gettempdir()) / f"vsf_studio_{filename}.svg"
    try:
        data = _build_svg_bytes(icon_name, color, stroke_width)
        if not asset_path.exists() or asset_path.read_bytes() != data:
            asset_path.write_bytes(data)
    except OSError:
        return ""
    return asset_path.as_posix()


@lru_cache(maxsize=16)
def render_app_logo_pixmap(size: int = 32) -> QPixmap:
    """Render the unified VideoSubFinder Studio SVG logo into a crisp 2x-supersampled QPixmap."""
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    svg_path = base_dir / "assets" / "app_icon.svg"
    if not svg_path.exists():
        return render_svg_pixmap("brand_film", "#818CF8", size, stroke_width=2.0)

    scale = 2
    px = size * scale
    pixmap = QPixmap(px, px)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg_path.read_bytes()))
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap

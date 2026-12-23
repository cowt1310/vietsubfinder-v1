"""
VideoSubFinder Modern — Entry point (GUI & optional CLI headless mode).

Based on the hardsub detection concepts of VideoSubFinder by Simeon Kosnitsky (GPLv2),
reimagined in Python with OpenCV, RapidOCR (PP-OCRv6/v5), ONNX Runtime DirectML, and PySide6.
"""

from __future__ import annotations

import argparse
import ctypes
import multiprocessing
from pathlib import Path
import sys


def _set_windows_app_id() -> None:
    """Ensure Windows taskbar uses our custom app icon instead of python.exe's icon."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "videosubfinder.studio.3.0"
            )
        except Exception:
            pass


def _resolve_asset(rel_path: str) -> Path:
    """Resolve asset path both in normal source execution and PyInstaller frozen bundle."""
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base_dir / rel_path


def run_cli(args: argparse.Namespace) -> int:
    """Run headless CLI extraction directly from video to .srt."""
    from vsf_core.exporter import export_srt
    from vsf_core.models import ROIBox, ScanConfig
    from vsf_core.ocr_engine import SubtitleOCREngine
    from vsf_core.pipeline import run_extraction_pipeline

    video_path = Path(args.input)
    if not video_path.exists():
        print(f"[ERROR] Không tìm thấy file video: {video_path}", file=sys.stderr)
        return 1

    out_path = Path(args.output) if args.output else video_path.with_suffix(".srt")
    roi = ROIBox(left=args.left, top=args.top, right=args.right, bottom=args.bottom).normalized()
    cfg = ScanConfig(
        roi=roi,
        sample_fps=args.fps,
        language=args.lang,
        use_kmeans_filter=args.kmeans,
        prefer_gpu=not args.cpu,
        share_cpu=args.share_cpu,
        detector=args.detector,
        text_alignment=args.align,
    )

    engine = SubtitleOCREngine(language=cfg.language, prefer_gpu=cfg.prefer_gpu)
    print(f"[VideoSubFinder Modern] Thiết bị chạy: {engine.device_label}")
    print(f"[VideoSubFinder Modern] Đang quét: {video_path} ...")

    entries = run_extraction_pipeline(
        video_path=video_path,
        config=cfg,
        ocr_engine=engine,
        on_progress=lambda pct, fps: print(
            f"\r  Tiến độ: {pct:5.1f}%  |  Tốc độ: {fps:6.1f} FPS", end="", flush=True
        ),
    )
    print()
    export_srt(entries, out_path)
    print(f"[DONE] Đã xuất {len(entries)} dòng phụ đề ra file: {out_path}")
    return 0


def run_gui(initial_video: str | None = None) -> int:
    """Launch the modern PySide6 desktop application."""
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication
    from vsf_ui.main_window import MainWindow
    from vsf_ui.theme import APP_STYLESHEET

    _set_windows_app_id()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)

    icon_path = _resolve_asset("assets/videosubfinder.ico")
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))
    win = MainWindow(icon_path=icon_path)
    win.show()

    if initial_video and Path(initial_video).exists():
        win.load_video(initial_video)

    return app.exec()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VideoSubFinder Modern — Tách phụ đề cứng (Hardsub) ra file .SRT bằng AI GPU"
    )
    parser.add_argument("-i", "--input", help="Đường dẫn video đầu vào (chạy CLI nếu kèm --cli)")
    parser.add_argument("-o", "--output", help="Đường dẫn file .srt đầu ra")
    parser.add_argument("--cli", action="store_true", help="Chạy chế độ dòng lệnh không mở giao diện")
    parser.add_argument(
        "--lang",
        default="vi",
        choices=["vi", "multi", "latin", "korean", "images_only"],
    )
    parser.add_argument("--fps", type=float, default=15.0, help="Tốc độ lấy mẫu khung hình (mặc định 15 FPS, giống giao diện)")
    parser.add_argument(
        "--detector",
        default="default",
        choices=["default", "original"],
        help="Bộ dò sub: default (bản Python) hoặc original (theo luật bản C++ gốc)",
    )
    parser.add_argument(
        "--align",
        default="center",
        choices=["center", "any"],
        help="Vị trí chữ với --detector original: center (giữa màn hình) hoặc any (cả lệch trái, phải)",
    )
    parser.add_argument("--kmeans", action="store_true", help="Bật lọc nền K-Means trước khi OCR")
    parser.add_argument("--cpu", action="store_true", help="Ép chạy bằng CPU thay vì GPU DirectML")
    parser.add_argument("--share-cpu", action="store_true", help="Chỉ dùng khoảng nửa số nhân CPU để máy vẫn làm việc khác được")
    parser.add_argument("--top", type=float, default=0.72, help="Tỷ lệ cạnh trên vùng ROI (0.0 - 1.0)")
    parser.add_argument("--bottom", type=float, default=0.96, help="Tỷ lệ cạnh dưới vùng ROI (0.0 - 1.0)")
    parser.add_argument("--left", type=float, default=0.05, help="Tỷ lệ cạnh trái vùng ROI (0.0 - 1.0)")
    parser.add_argument("--right", type=float, default=0.95, help="Tỷ lệ cạnh phải vùng ROI (0.0 - 1.0)")

    args = parser.parse_args()
    if args.cli:
        if not args.input:
            parser.error("Chế độ --cli yêu cầu truyền đường dẫn video qua -i / --input")
        return run_cli(args)

    return run_gui(initial_video=args.input)


if __name__ == "__main__":
    multiprocessing.freeze_support()  # the packaged .exe starts scan processes from itself
    raise SystemExit(main())


"""Data models and timestamp utilities for VideoSubFinder Modern."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import numpy as np


LANGUAGE_CHOICES: dict[str, str] = {
    "vi": "Tiếng Việt đầy đủ dấu (AsterNet AI + GPU Det)",
    "multi": "Đa ngôn ngữ: Trung / Anh / Nhật (PP-OCRv6 Offline)",
    "latin": "Tiếng Anh / Latin Châu Âu (PP-OCRv5)",
    "korean": "Tiếng Hàn (PP-OCRv5)",
    "images_only": "Chỉ tách khung thời gian & xuất ảnh chữ (Không OCR)",
}


@dataclass(slots=True)
class ROIBox:
    """Normalized region of interest [0.0 .. 1.0] relative to video frame dimensions."""

    left: float = 0.05
    top: float = 0.72
    right: float = 0.95
    bottom: float = 0.96

    def normalized(self) -> ROIBox:
        l = max(0.0, min(1.0, min(self.left, self.right)))
        r = max(0.0, min(1.0, max(self.left, self.right)))
        t = max(0.0, min(1.0, min(self.top, self.bottom)))
        b = max(0.0, min(1.0, max(self.top, self.bottom)))
        if r - l < 0.04:
            r = min(1.0, l + 0.04)
            l = max(0.0, r - 0.04)
        if b - t < 0.04:
            b = min(1.0, t + 0.04)
            t = max(0.0, b - 0.04)
        return ROIBox(l, t, r, b)

    def to_pixel_rect(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Convert normalized ROI to (x1, y1, x2, y2) clamped pixel coordinates."""
        box = self.normalized()
        x1 = int(round(box.left * frame_w))
        y1 = int(round(box.top * frame_h))
        x2 = int(round(box.right * frame_w))
        y2 = int(round(box.bottom * frame_h))
        x1 = max(0, min(frame_w - 8, x1))
        y1 = max(0, min(frame_h - 8, y1))
        x2 = max(x1 + 8, min(frame_w, x2))
        y2 = max(y1 + 8, min(frame_h, y2))
        return x1, y1, x2, y2


@dataclass(slots=True)
class ScanConfig:
    """Configuration parameters for hardsub detection and OCR pipeline."""

    roi: ROIBox = field(default_factory=ROIBox)
    start_ms: int = 0
    end_ms: int = 0  # 0 = until end of video
    sample_fps: float = 15.0
    edge_density_threshold: float = 0.016
    frame_change_threshold: float = 0.25
    min_duration_ms: int = 160
    merge_gap_ms: int = 450
    language: str = "vi"
    use_kmeans_filter: bool = False
    kmeans_clusters: int = 3
    min_ocr_confidence: float = 0.45
    prefer_gpu: bool = True
    share_cpu: bool = False  # use about half of the cores, so that other programs stay quick
    save_images_dir: str = ""
    detector: str = "default"  # "default" | "original" (rules of the C++ VideoSubFinder)
    text_alignment: str = "center"  # "center" | "any" (left or right too); detector "original" only


@dataclass(slots=True)
class CandidateSegment:
    """A temporal segment where stable subtitle-like edges were detected."""

    start_ms: int
    end_ms: int
    frame_crop_bgr: np.ndarray
    raw_crop_bgr: np.ndarray | None = None
    # Other raw frames of the same cue, OCR'd only when the main frame reads empty or garbled
    alt_raw_crops: list[np.ndarray] = field(default_factory=list)
    # Darkest value of every pixel while the cue was visible (detector "original" only)
    darkest_crop_bgr: np.ndarray | None = None
    # What stands right above the region at that time, as (raw, darkest): a subtitle may have one more line there
    above_bgr: tuple[np.ndarray, np.ndarray] | None = None
    # Strokes of the letters inside the region (maybe at a smaller scale), where letter_tracker.py found them
    letters: np.ndarray | None = None
    # The letters of the segment before this one were on screen until this one began (detector "original" only).
    # With equal text both are one subtitle; without this flag it left the screen and was shown again.
    continues: bool = False


@dataclass(slots=True)
class SubtitleEntry:
    """A recognized and timestamped subtitle line."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    confidence: float = 1.0
    crop_jpeg: bytes | None = None


def ms_to_srt_timestamp(ms: int) -> str:
    """Format milliseconds into SubRip timestamp HH:MM:SS,mmm."""
    ms = max(0, int(round(ms)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def ms_to_display_time(ms: int) -> str:
    """Format milliseconds into compact UI display HH:MM:SS.mmm."""
    return ms_to_srt_timestamp(ms).replace(",", ".")


_SRT_TS_RE = re.compile(r"^\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*$")


def srt_timestamp_to_ms(ts: str) -> int:
    """Parse HH:MM:SS,mmm or HH:MM:SS.mmm into milliseconds."""
    m = _SRT_TS_RE.match(ts)
    if not m:
        raise ValueError(f"Invalid timestamp format: {ts!r}")
    h, mnt, s, ms_str = m.groups()
    millis = int(ms_str.ljust(3, "0")[:3])
    return int(h) * 3_600_000 + int(mnt) * 60_000 + int(s) * 1_000 + millis

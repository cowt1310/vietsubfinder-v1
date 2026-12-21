"""Option 2: OCR a folder of subtitle images saved by this tool and turn them into SubtitleEntry rows."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Callable

import cv2
import numpy as np

from vsf_core.models import SubtitleEntry
from vsf_core.vision_cleaner import encode_crop_jpeg

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
# Old saves carry only a start time: end = next image's start, capped at this length
MAX_GUESSED_DURATION_MS = 3000

_TS = r"(\d+)_(\d{2})_(\d{2})_(\d{3})"
# sub_0001_00_00_52_766.png (old) or sub_0001_00_00_52_766__00_00_53_565.png (new)
_NAME_RE = re.compile(rf"^sub_\d+_{_TS}(?:__{_TS})?$", flags=re.IGNORECASE)


def _ms(h: str, m: str, s: str, ms: str) -> int:
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(ms)


def parse_image_timing(stem: str) -> tuple[int, int | None] | None:
    """Return (start_ms, end_ms or None) from a saved image's file stem, or None if it is not one."""
    m = _NAME_RE.match(stem)
    if not m:
        return None
    start = _ms(*m.group(1, 2, 3, 4))
    end = _ms(*m.group(5, 6, 7, 8)) if m.group(5) else None
    return start, end


def list_timed_images(folder: str | Path) -> list[tuple[Path, int, int]]:
    """List (path, start_ms, end_ms) for every saved subtitle image in `folder`, sorted by start time."""
    found: list[tuple[Path, int, int | None]] = []
    for p in Path(folder).iterdir():
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        timing = parse_image_timing(p.stem)
        if timing is not None:
            found.append((p, timing[0], timing[1]))
    found.sort(key=lambda t: (t[1], t[0].name))

    out: list[tuple[Path, int, int]] = []
    for i, (p, start, end) in enumerate(found):
        if end is None or end <= start:
            end = start + MAX_GUESSED_DURATION_MS
            if i + 1 < len(found) and found[i + 1][1] > start:
                end = min(end, found[i + 1][1])
        out.append((p, start, end))
    return out


def _read_image_unicode_safe(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def run_image_import(
    folder: str | Path,
    ocr_engine,
    min_confidence: float = 0.45,
    on_progress: Callable[[float, float], None] | None = None,
    on_entry_added: Callable[[SubtitleEntry], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[SubtitleEntry]:
    """OCR each saved subtitle image. Images OCR cannot read are kept with empty text and confidence 0 for manual typing."""
    items = list_timed_images(folder)
    results: list[SubtitleEntry] = []
    for i, (path, start, end) in enumerate(items):
        if should_cancel and should_cancel():
            break
        img = _read_image_unicode_safe(path)
        text, conf = ("", 0.0)
        if img is not None:
            text, conf = ocr_engine.recognize_crop(img, min_confidence=min_confidence)
        entry = SubtitleEntry(
            index=len(results) + 1,
            start_ms=start,
            end_ms=end,
            text=text,
            confidence=conf if text else 0.0,
            crop_jpeg=encode_crop_jpeg(img) if img is not None else None,
        )
        results.append(entry)
        if on_entry_added:
            on_entry_added(entry)
        if on_progress:
            on_progress(100.0 * (i + 1) / len(items), 0.0)
    return results

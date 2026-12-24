"""SubRip (.srt) subtitle formatter, exporter, and parser."""

from __future__ import annotations

from pathlib import Path
import re

from vsf_core.models import SubtitleEntry, ms_to_srt_timestamp, srt_timestamp_to_ms


def format_srt(entries: list[SubtitleEntry]) -> str:
    """Format a list of SubtitleEntry items into standard UTF-8 SRT text."""
    blocks: list[str] = []
    out_idx = 1
    for item in sorted(entries, key=lambda e: e.start_ms):
        cleaned_text = item.text.strip()
        if not cleaned_text:
            continue
        start_ms = max(0, item.start_ms)
        end_ms = max(start_ms + 100, item.end_ms)
        blocks.append(
            f"{out_idx}\n"
            f"{ms_to_srt_timestamp(start_ms)} --> {ms_to_srt_timestamp(end_ms)}\n"
            f"{cleaned_text}"
        )
        out_idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def export_srt(entries: list[SubtitleEntry], output_path: str | Path) -> Path:
    """Write SubtitleEntry items to an .srt file (UTF-8) and return its Path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = format_srt(entries)
    path.write_text(content, encoding="utf-8")
    return path


_BLOCK_SPLIT_RE = re.compile(r"\r?\n\r?\n+")
# Capture only the two timestamps so trailing SRT position tags ("X1:.. X2:..") or styling are ignored
_TS_PATTERN = r"\d+:\d{2}:\d{2}[,.]\d{1,3}"
_ARROW_RE = re.compile(rf"^\s*({_TS_PATTERN})\s*-->\s*({_TS_PATTERN})")


def parse_srt(content: str) -> list[SubtitleEntry]:
    """Parse SRT string content into a list of SubtitleEntry objects."""
    entries: list[SubtitleEntry] = []
    raw_blocks = _BLOCK_SPLIT_RE.split(content.strip())
    for block in raw_blocks:
        lines = [ln.strip("\r") for ln in block.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_line_idx = 1 if _ARROW_RE.match(lines[1]) else (0 if _ARROW_RE.match(lines[0]) else -1)
        if ts_line_idx == -1:
            continue
        m = _ARROW_RE.match(lines[ts_line_idx])
        if not m:
            continue
        try:
            start_ms = srt_timestamp_to_ms(m.group(1))
            end_ms = srt_timestamp_to_ms(m.group(2))
        except ValueError:
            # Skip one malformed cue instead of failing the whole import
            continue
        text = "\n".join(lines[ts_line_idx + 1 :]).strip()
        if text:
            entries.append(
                SubtitleEntry(
                    index=len(entries) + 1,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    confidence=0.99,  # nobody measured it, so an AI may correct the line
                )
            )
    return entries


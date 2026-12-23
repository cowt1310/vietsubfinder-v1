"""
Counts the marks above the letters of a line, to check the accents that a recognizer reports.

A recognizer has read a lot of Vietnamese and "sees" the usual word: "Người" where the picture plainly
shows "Ngươi". How many separate marks float above a word (dots of i, accents) needs no
knowledge of the language, and most words that get confused differ in it.
"""

from __future__ import annotations

from dataclasses import dataclass
import unicodedata

import cv2
import numpy as np

_TONES_ABOVE = "\u0300\u0301\u0303\u0309"
_SHAPES_ABOVE = "\u0302\u0306"  # circumflex, breve


@dataclass(frozen=True, slots=True)
class Marks:
    """What floats above one word: `count` separate marks, `large` of them big enough to be two in one."""

    count: int
    large: int


def expected_marks(word: str) -> int:
    """Marks above the letters of a word when none of them touch."""
    count = 0
    for letter in unicodedata.normalize("NFC", word):
        base, *signs = unicodedata.normalize("NFD", letter)
        tone = any(s in _TONES_ABOVE for s in signs)
        count += tone + any(s in _SHAPES_ABOVE for s in signs)
        count += base in "ij" and not tone  # an accent takes the place of the dot
    return count


def fits(word: str, seen: Marks) -> bool:
    return seen.count <= expected_marks(word) <= seen.count + seen.large


def count_marks(line: np.ndarray, words: list[str]) -> list[Marks | None]:
    """
    The marks above every word of a cleaned line (bright letters on black); None where that is unclear.

    The line is cut at its widest gaps. When most of the other words do not have the marks they should
    have, the picture is not clean enough or the font is unusual, and nothing is reported.
    """
    nothing: list[Marks | None] = [None] * len(words)
    # Letters are white or at least light; what is left of a coloured background is darker than they are
    value = cv2.cvtColor(line, cv2.COLOR_BGR2GRAY) if line.ndim == 3 else line
    top = float(np.percentile(value, 99.5)) if value.size else 0.0
    if not words or top < 60:
        return nothing
    count, labels, stats, _ = cv2.connectedComponentsWithStats((value > 0.75 * top).astype(np.uint8), connectivity=8)
    parts = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        inside = labels[y : y + h, x : x + w] == k
        if value[y : y + h, x : x + w][inside].max() >= 0.9 * top:
            parts.append((x, y, w, h, area))
    letters = _letter_rows(parts)
    if letters is None:
        return nothing
    upper, base = letters
    size = base - upper
    parts = [p for p in parts if p[4] >= 0.006 * size * size and p[1] < base + 0.6 * size]
    spans = _word_spans(parts, len(words), size)
    if spans is None:
        return nothing
    seen = []
    for left, right in spans:
        marks = [(w, h) for x, y, w, h, _ in parts if left <= x + w / 2 <= right and y + h <= upper + 0.12 * size]
        seen.append(Marks(len(marks), sum(h >= 0.42 * size or w >= 0.68 * size for w, h in marks)))
    good = [fits(word, s) for word, s in zip(words, seen)]
    result: list[Marks | None] = []
    for i, marks in enumerate(seen):
        others = good[:i] + good[i + 1 :]
        result.append(marks if sum(others) >= 0.66 * len(others) else None)
    return result


def _letter_rows(parts: list[tuple[int, ...]]) -> tuple[float, float] | None:
    """Upper and lower end of the small letters without ascenders."""
    heights = [p[3] for p in parts]
    if not heights:
        return None
    large = [p for p in parts if p[3] >= 0.4 * max(heights)]
    base = float(np.median([p[1] + p[3] for p in large]))
    standing = [p for p in large if abs(p[1] + p[3] - base) <= 0.12 * max(heights)]
    if not standing:
        return None
    tops = np.sort([p[1] for p in standing])
    upper = float(np.percentile(tops, 70))
    return (upper, base) if base - upper >= 6 else None


def _word_spans(parts: list[tuple[int, ...]], words: int, size: float) -> list[tuple[float, float]] | None:
    """Left and right end of each word, or None when the gaps do not tell the words apart."""
    if not parts:
        return None
    spans: list[list[float]] = []
    for x, _, w, _, _ in sorted(parts):
        if spans and x <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], x + w)
        else:
            spans.append([x, x + w])
    gaps = sorted(((b[0] - a[1], i) for i, (a, b) in enumerate(zip(spans, spans[1:]))), reverse=True)
    if len(gaps) < words - 1:
        return None
    chosen, rest = gaps[: words - 1], gaps[words - 1 :]
    if chosen and rest and chosen[-1][0] < 1.25 * rest[0][0]:
        return None
    if words == 1 and rest and rest[0][0] > 0.5 * size:
        return None
    result, start = [], 0
    for i in sorted(i for _, i in chosen):
        result.append((spans[start][0], spans[i][1]))
        start = i + 1
    result.append((spans[start][0], spans[-1][1]))
    return result

"""
Learns during a scan where the subtitles of the video stand.

A single letter is easily "read" in leaves, jewellery or folds of a dress, yet "Ừ" is a real line.
What the picture leaves open, the place decides: a subtitle has the height of the other subtitles,
stands on the same rows and, where they are centred, in the same middle.
"""

from __future__ import annotations

import numpy as np

from vsf_core.stable_reader import LineRead, letters_of

MIN_LINES = 20  # sure lines to see before anything is judged
SHORT = 2  # letters up to which a line needs the right place


class SubtitleLayout:
    """Feed it the lines of every cue in the order of the video."""

    def __init__(self) -> None:
        self._known: list[tuple[float, float, float]] = []  # middle x, middle y, height of sure lines

    def select(self, lines: list[LineRead]) -> list[LineRead]:
        """The lines without one or two letters at a place where this video has no subtitles."""
        kept = [line for line in lines if len(letters_of(line.text)) > SHORT or self._fits(line)]
        self._known += [
            _place(line) for line in kept if line.confidence >= 0.9 and len(letters_of(line.text)) >= 4
        ]
        return kept

    def _fits(self, line: LineRead) -> bool:
        if len(self._known) < MIN_LINES:
            return True
        x, y, height = _place(line)
        low, middle, high = np.percentile(np.array(self._known), [5, 50, 95], axis=0)
        usual = middle[2]
        if not 0.4 * usual <= height <= 1.7 * usual or not low[1] - 0.5 * usual <= y <= high[1] + 0.5 * usual:
            return False
        centred = high[0] - low[0] <= usual
        return not centred or abs(x - middle[0]) <= usual


def _place(line: LineRead) -> tuple[float, float, float]:
    x1, y1, x2, y2 = line.box
    return (x1 + x2) / 2, (y1 + y2) / 2, float(y2 - y1)

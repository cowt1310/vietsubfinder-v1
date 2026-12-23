"""
Subtitle detector that follows the rules of the original C++ VideoSubFinder.

Ported from IPAlgorithms.cpp / SSAlgorithms.cpp of VideoSubFinder by Simeon Kosnitsky (GPLv2),
with the values of its default general.cfg and centred text alignment. The idea in short:

1. Every frame becomes a mask of text-like strokes: strong edges, grouped in rows that are
   dense enough, not too far from the horizontal centre, and tall enough to be letters.
2. A subtitle exists only where that mask AND the brightness stay the same for
   `sub_frame_length` consecutive frames, so moving background falls out by itself.
3. Two moments show the same subtitle when their stroke edges agree on every text line.
   A cue is never cut because it is long.

Deliberate differences from the C++ code: frames larger than 1280x720 are analysed at that size (the
rules check every frame, which is slow at 1080p; returned crops keep full size), a frame without
any clear edge gives an empty mask (the C++ thresholds are relative, so they turn a black frame
fully white and compression noise into strokes), a cue still visible at the end of the scan range
is emitted instead of lost, a permanent translucent watermark is taken out of every frame first (it
would hide short subtitles on its row), and every frame is checked for the letters of the current
cue, so that a line shown twice with only a frame or two in between gives two segments.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
import multiprocessing
import os
from pathlib import Path
import time
from typing import Callable, Iterator

import cv2
import numpy as np

from vsf_core import workload
from vsf_core.detector import VideoMetadata, apply_kmeans_text_filter, probe_video
from vsf_core.letter_tracker import LetterTracker, TrackedText
from vsf_core.models import CandidateSegment, ScanConfig
from vsf_core.static_overlay import StaticOverlay


MAX_WORK_WIDTH, MAX_WORK_HEIGHT = 1280, 720
FADE_MS = 500  # subtitles that fade in are fully visible after this time
SHOWN = 0.5  # _Stored.presence from which on a frame shows the subtitle
PATTERN_POINTS = 6000  # pixels that _Stored.presence looks at
ABOVE = 0.12  # share of the frame height that is kept above the region: room for one more line of text
# A step of 24 levels in one YUV channel gives edge strength 16 * 24. Without any edge that strong there is no
# readable text, only compression noise that the relative thresholds would blow up into strokes.
MIN_EDGE_PEAK = 16 * 24


@dataclass(frozen=True, slots=True)
class OriginalRules:
    """Default general.cfg values; sizes given as ratios refer to the full video frame."""

    frame_w: int
    frame_h: int
    sub_frame_length: int = 8
    moderate_threshold: float = 0.25
    segment_height: int = 3
    between_text_distance: float = 0.07
    text_centre_offset: float = 0.2
    min_points_number: int = 30
    min_points_density: float = 0.3
    min_edge_points_density: float = 0.2
    min_symbol_height: float = 0.02
    min_sub_height: float = 12.0 / 720.0
    text_percent: float = 0.3
    min_text_len: float = 0.022  # of the ROI width
    edge_line_error: float = 0.3
    luminance_line_error: float = 0.3
    max_luminance_down: int = 20
    max_luminance_up: int = 40
    alignment: str = "center"  # or "any": text may stand left or right, and more of the scene passes for text

    def __post_init__(self) -> None:
        if self.alignment not in ("center", "any"):
            raise ValueError(f"Unknown text alignment: {self.alignment}")


@dataclass(slots=True)
class _FrameData:
    """One analysed frame. `luma` is Y + 255 so that 0 can mean "not stable"."""

    pos_ms: int
    bgr: np.ndarray  # the region and what is kept above it; the other pictures show the region only
    found: bool
    text: np.ndarray
    edges: np.ndarray
    luma: np.ndarray


@dataclass(slots=True)
class _Stored:
    """Reference images of one subtitle."""

    text: np.ndarray
    edges: np.ndarray
    luma: np.ndarray
    bgr: np.ndarray
    alt_bgr: np.ndarray | None = None
    darkest: np.ndarray | None = None  # per-pixel minimum over the frames that show this subtitle

    level: float = 0.0  # brightness on the strokes, to tell fully shown text from a fade
    end: int = -1  # first frame after the subtitle, once that is known
    gone_at: int | None = None  # first frame from `end` on that no longer shows its letters, once one was seen
    above: int = 0  # rows of the colour pictures above the region
    _pattern: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    def presence(self, bgr: np.ndarray) -> float:
        """
        How much of this subtitle a crop shows: about 1 with all of it, 0 without it.

        It is the slope of the crop against the subtitle's own picture, on the letters and what surrounds
        them. Strokes of a watermark or of a scene behind the letters hardly count, and a bright scene
        does not pass for white letters, as it has no contrast where the letters have theirs.
        """
        if self._pattern is None or self._pattern[0] is not self.bgr:
            height, width = self.bgr.shape[:2]
            near = cv2.dilate(self.text, np.ones((5, 5), np.uint8))
            near = cv2.resize(near, (width, height - self.above), interpolation=cv2.INTER_NEAREST)
            points = np.flatnonzero(near) + self.above * width
            points = points[:: max(1, len(points) // PATTERN_POINTS)]
            shape = self.bgr.reshape(-1, 3)[points].astype(np.float32)
            shape -= shape.mean(axis=0)
            self._pattern = self.bgr, points, shape
        _, points, shape = self._pattern
        power = float((shape * shape).sum())
        return float((bgr.reshape(-1, 3)[points] * shape).sum()) / power if power else 0.0

    def darken(self, bgr: np.ndarray, luma: np.ndarray, elapsed_ms: int) -> None:
        """Add a frame to `darkest`, but only frames in which the text is fully faded in."""
        level = cv2.mean(luma, self.text)[0]
        if self.darkest is None or (elapsed_ms <= FADE_MS and level > 1.1 * self.level):
            self.bgr, self.darkest, self.level = bgr, bgr.copy(), level
        elif level >= 0.85 * self.level and self.presence(bgr) >= SHOWN:
            cv2.min(self.darkest, bgr, self.darkest)

    def darken_between(self, crops: list[np.ndarray], luma_before: np.ndarray, luma_after: np.ndarray) -> None:
        """Add frames that were not analysed, when the text is fully visible right before and after them."""
        if self.darkest is not None and all(
            cv2.mean(luma, self.text)[0] >= 0.85 * self.level for luma in (luma_before, luma_after)
        ):
            for bgr in crops:
                cv2.min(self.darkest, bgr, self.darkest)


# --------------------------------------------------------------------------- per-frame mask

_EDGE_V = np.array([[3, 10, 3], [0, 0, 0], [-3, -10, -3]], np.float32)
_EDGE_H = np.array([[3, 0, -3], [10, 0, -10], [3, 0, -3]], np.float32)
_EDGE_D1 = np.array([[10, 3, 0], [3, 0, -3], [0, -3, -10]], np.float32)
_EDGE_D2 = np.array([[0, 3, 10], [-3, 0, 3], [-10, -3, 0]], np.float32)

_SMOOTH = np.array(
    [[2, 4, 5, 4, 2], [4, 10, 20, 10, 4], [5, 20, 40, 20, 5], [4, 10, 20, 10, 4], [2, 4, 5, 4, 2]], np.float32
)
_SURROUND = np.array(
    [[8, 5, 4, 5, 8], [5, 2, 1, 2, 5], [4, 1, 0, 1, 4], [5, 2, 1, 2, 5], [8, 5, 4, 5, 8]], np.float32
)
_BLOCK_ROWS = 32


def _clear_border(im: np.ndarray, size: int) -> None:
    im[:size] = 0
    im[-size:] = 0
    im[:, :size] = 0
    im[:, -size:] = 0


def _channel_edges(plane: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of one colour plane: (strongest of 4 directions, diagonal, vertical-gradient) edge strengths."""
    zero = np.zeros(plane.shape, np.int16)

    def strength(kernel: np.ndarray) -> np.ndarray:
        # filter2D correlates, so the kernels read like the pixel neighbourhood
        return cv2.absdiff(cv2.filter2D(plane, cv2.CV_16S, kernel), zero)

    vert, diag = strength(_EDGE_V), strength(_EDGE_D1)
    strongest = cv2.max(cv2.max(vert, strength(_EDGE_H)), cv2.max(diag, strength(_EDGE_D2)))
    return strongest, diag, vert


def _apply_valley_threshold(im: np.ndarray) -> None:
    """Per 32-row block: zero everything below the histogram valley between its two main peaks."""
    for top in range(0, im.shape[0], _BLOCK_ROWS):
        block = im[top : top + _BLOCK_ROWS]
        size = int(cv2.minMaxLoc(block)[1]) + 1
        hist = cv2.calcHist([block], [0], None, [size], [0, size]).ravel()
        hist[0] = 0
        used = np.flatnonzero(hist)
        if used.size == 0:
            continue
        low, high = int(used[0]), int(used[-1])
        mid = (low + high) // 2
        left = low + int(np.argmax(hist[low:mid])) if mid > low else low
        right = mid + int(np.argmax(hist[mid : high + 1]))
        thr = left if hist[left] < hist[right] else right
        between = hist[left + 1 : right]
        if between.size:
            lowest = int(np.argmin(between))
            if between[lowest] < hist[thr]:
                thr = left + 1 + lowest
        cv2.threshold(block, thr - 1, 0, cv2.THRESH_TOZERO, dst=block)


def _moderate_threshold(im: np.ndarray, ratio: float) -> np.ndarray:
    peak = int(cv2.minMaxLoc(im)[1])
    if peak == 0:
        return np.zeros(im.shape, np.uint8)
    return cv2.inRange(im, int(peak * ratio), 65535)


def _stroke_mask(total: np.ndarray, ratio: float) -> np.ndarray:
    _apply_valley_threshold(total)
    # float32 holds these sums (< 2**24) exactly, and quotients below 2**16 cannot round up to the next integer
    smooth = (cv2.filter2D(total.astype(np.float32), cv2.CV_32F, _SMOOTH) / 220).astype(np.uint16)
    _clear_border(smooth, 2)
    around = (cv2.filter2D(smooth.astype(np.float32), cv2.CV_32F, _SURROUND) / 100).astype(np.uint16)
    around = cv2.bitwise_and(around, around, mask=cv2.inRange(smooth, 1, 65535))
    mixed = cv2.bitwise_and(smooth, around) + (cv2.bitwise_xor(smooth, around) >> 1)  # average without overflow
    _clear_border(mixed, 2)
    return _moderate_threshold(mixed, ratio)


def _colour_sums(planes: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Plain Y+U+V and colour-weighted Y+5(U+V) edge sums, without the 1 px border."""
    y, u, v = (plane.view(np.uint16) for plane in planes)
    chroma = cv2.add(u, v)
    plain = cv2.add(y, chroma)
    # An edge is at most 16 * 255 strong, so Y + 5(U + V) stays below 65536
    coloured = cv2.add(cv2.add(plain, cv2.add(chroma, chroma)), cv2.add(chroma, chroma))
    _clear_border(plain, 1)
    _clear_border(coloured, 1)
    return plain, coloured


def _frame_masks(bgr: np.ndarray, rules: OriginalRules) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (stroke mask, edge mask, Y channel) of one ROI crop."""
    planes = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV))
    strongest, diag, vert = zip(*map(_channel_edges, planes))
    thr = rules.moderate_threshold

    if max(int(s[1:-1, 1:-1].max()) for s in strongest) < MIN_EDGE_PEAK:
        empty = np.zeros(bgr.shape[:2], np.uint8)
        return empty, empty, planes[0]
    plain, coloured = _colour_sums(strongest)
    strokes = cv2.bitwise_or(_stroke_mask(plain, thr), _stroke_mask(coloured, thr))

    edges = np.zeros(bgr.shape[:2], np.uint8)
    for parts in (diag, vert):
        for total in _colour_sums(parts):
            edges |= _moderate_threshold(total, thr)
    return strokes, edges, planes[0]


# --------------------------------------------------------------------------- row rules


def _runs(flags: np.ndarray) -> tuple[list[int], list[int]]:
    """First and last index of every run of True."""
    padded = np.zeros(flags.size + 2, bool)
    padded[1:-1] = flags
    change = np.flatnonzero(padded[1:] != padded[:-1]).tolist()
    return change[0::2], [c - 1 for c in change[1::2]]


def _farther_end(lb: list[int], le: list[int], a: int, b: int, off2_max: int, width: int) -> int:
    """Which of runs a < b is less likely to belong to centred text."""
    centre2, centre = width - 1, (width - 1) // 2
    off_a, off_b = abs(lb[a] + le[a] - centre2), abs(lb[b] + le[b] - centre2)
    too_right = (lb[b] + le[b] - centre * 2) * 2 >= off2_max or lb[b] >= centre
    if too_right or (off_a <= off2_max and (le[b] - lb[b]) < (le[a] - lb[a])):
        return b
    return a if off_a > off_b else b


def _filter_row_runs(
    lb: list[int], le: list[int], edge_count: list[int], width: int, rules: OriginalRules
) -> tuple[list[int], list[int]]:
    """Apply the original per-row rules to the runs of one strip until nothing changes."""
    gap_max = int(rules.between_text_distance * rules.frame_w)
    off2_max = 2 * int(rules.text_centre_offset * rules.frame_w)
    centre2, centre = width - 1, (width - 1) // 2
    nothing: tuple[list[int], list[int]] = ([], [])
    if rules.alignment == "any":
        points = sum([edge_count[e + 1] - edge_count[b] for b, e in zip(lb, le)])
        return (lb, le) if points >= rules.min_points_number else nothing

    def drop(i: int) -> None:
        del lb[i], le[i]

    while lb:
        count_before = len(lb)

        # Runs separated by a wide gap: drop the one farther from the centre
        while True:
            pass_count = len(lb)
            i = len(lb) - 2
            while 0 <= i < len(lb) - 1:
                if lb[i + 1] - le[i] > gap_max:
                    drop(_farther_end(lb, le, i, i + 1, off2_max, width))
                    if i == len(lb) - 1:
                        i -= 1
                    continue
                i -= 1
            if len(lb) == pass_count:
                break

        # Whole row shifted away from the centre: trim its ends until it is centred
        if abs(le[-1] + lb[0] - centre2) > off2_max:
            centred = False
            while len(lb) > 1:
                without_last = abs(le[-2] + lb[0] - centre2)
                without_first = abs(le[-1] + lb[1] - centre2)
                drop(0 if without_last > without_first else -1)
                if lb[0] >= centre or le[-1] <= centre:
                    break
                if abs(le[-1] + lb[0] - centre2) <= off2_max:
                    centred = True
                    break
            if not centred:
                return nothing

        # Two runs farther apart than they are wide
        if len(lb) == 2 and lb[1] - le[0] - 1 > max(le[0] - lb[0], le[1] - lb[1]) + 1:
            return nothing

        # Too sparse row
        while len(lb) > 1:
            filled = sum(le) - sum(lb) + len(lb)
            if filled >= rules.min_points_density * (le[-1] - lb[0] + 1):
                break
            drop(_farther_end(lb, le, 0, len(lb) - 1, off2_max, width))

        # Too few stroke edges
        while lb:
            area = (sum(le) - sum(lb) + len(lb)) * rules.segment_height
            points = sum([edge_count[e + 1] - edge_count[b] for b, e in zip(lb, le)])
            if points < rules.min_points_number:
                return nothing
            if points >= rules.min_edge_points_density * area:
                break
            drop(_farther_end(lb, le, 0, len(lb) - 1, off2_max, width) if len(lb) > 1 else 0)

        if not lb or lb[0] >= centre:
            return nothing
        if len(lb) == count_before:
            break
    return lb, le


def second_filtration(
    im: np.ndarray, edges: np.ndarray, first_row: int, last_row: int, rules: OriginalRules
) -> tuple[np.ndarray, bool]:
    """Keep only runs of `im` that look like centred text rows inside [first_row, last_row]."""
    h, w = im.shape
    seg_h = rules.segment_height
    out = im.copy()
    n_strips = max(0, (min(last_row + seg_h, h - 1) - first_row) // seg_h)
    stop = first_row + n_strips * seg_h
    if stop <= last_row:
        out[stop : last_row + 1] = 0
    if n_strips == 0:
        return out, False

    columns = im[first_row:stop].reshape(n_strips, seg_h, w).max(axis=1) > 0
    edge_points = (edges[first_row:stop].reshape(n_strips, seg_h, w) > 0).sum(axis=1, dtype=np.int32)
    # Rules only ever remove runs, so a strip short of edge points now can never pass
    possible = (edge_points * columns).sum(axis=1) >= rules.min_points_number

    found = False
    for k in range(n_strips):
        strip = out[first_row + k * seg_h : first_row + (k + 1) * seg_h]
        if not possible[k]:
            strip[:] = 0
            continue
        lb, le = _runs(columns[k])
        edge_count = [0, *np.cumsum(edge_points[k]).tolist()]
        n_before = len(lb)
        lb, le = _filter_row_runs(lb, le, edge_count, w, rules)
        if not lb:
            strip[:] = 0
            continue
        found = True
        if len(lb) != n_before:
            keep = np.zeros(w, bool)
            for b, e in zip(lb, le):
                keep[b : e + 1] = True
            strip[:, ~keep] = 0
    return out, found


def _rows_near(im: np.ndarray, distance: int) -> np.ndarray:
    """Rows of `im` that hold a point or lie within `distance` of such a row."""
    rows = im.any(axis=1).astype(np.uint8).reshape(-1, 1)
    return cv2.dilate(rows, np.ones((2 * distance + 1, 1), np.uint8)).ravel() > 0


def _row_blocks(im: np.ndarray) -> tuple[list[int], list[int]]:
    return _runs(im.any(axis=1))


def _extend_from_original(im: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Refill the bounding box of every text line with the points the row rules removed."""
    top, bottom = _row_blocks(im)
    left, right = [], []
    for t, b in zip(top, bottom):
        cols = np.flatnonzero(im[t : b + 1].any(axis=0))
        left.append(int(cols[0]))
        right.append(int(cols[-1]))

    k = len(top) - 2
    while k >= 0:
        gap = top[k + 1] - bottom[k] - 1
        heights = min(bottom[k] - top[k], bottom[k + 1] - top[k + 1]) + 1
        widths = min(right[k] - left[k], right[k + 1] - left[k + 1]) + 1
        if gap <= heights and gap <= widths:
            bottom[k] = bottom[k + 1]
            left[k], right[k] = min(left[k], left[k + 1]), max(right[k], right[k + 1])
            del top[k + 1], bottom[k + 1], left[k + 1], right[k + 1]
            if k == len(top) - 1:
                k -= 1
            continue
        k -= 1

    out = im.copy()
    for t, b, l, r in zip(top, bottom, left, right):
        out[t : b + 1, l : r + 1] |= original[t : b + 1, l : r + 1]
    return out


def _filter_strokes(
    strokes: np.ndarray, edges: np.ndarray, last_row: int, rules: OriginalRules
) -> tuple[np.ndarray, bool]:
    """Turn a raw stroke mask into the text mask of the frame (FilterTransformedImage)."""
    h, w = strokes.shape
    nothing = np.zeros((h, w), np.uint8), False
    grow = 2 * (int(rules.min_sub_height * rules.frame_h) // 2 or 1) + 1
    near_edges = cv2.dilate(edges, np.ones((grow, grow), np.uint8))
    original = cv2.bitwise_and(strokes, near_edges)
    rows_ok, found = second_filtration(original, edges, 0, last_row, rules)
    if not found:
        return nothing

    reach = int(rules.min_symbol_height * rules.frame_h) + 1
    restored = original.copy()
    restored[~_rows_near(rows_ok, reach)] = 0
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(restored, connectivity=8)
    touches = np.zeros(n_labels, bool)
    touches[labels[rows_ok > 0]] = True
    touches[0] = False
    widths, heights = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    symbol = (
        touches
        & (heights >= rules.min_symbol_height * rules.frame_h)
        & (widths > rules.segment_height)
        & (heights > rules.segment_height)
    )
    if not symbol.any():
        return nothing
    figures = (touches.astype(np.uint8) * 255)[labels]
    symbols = (symbol.astype(np.uint8) * 255)[labels]
    figures[~_rows_near(symbols, reach)] = 0
    return _extend_from_original(figures, original), True


def _drop_small_symbols(im: np.ndarray, rules: OriginalRules) -> tuple[np.ndarray, bool]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(im, connectivity=8)
    widths, heights = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    keep = (
        (heights >= rules.min_symbol_height * rules.frame_h)
        & (widths > rules.segment_height)
        & (heights > rules.segment_height)
    )
    keep[0] = False
    return (keep.astype(np.uint8) * 255)[labels], bool(keep.any())


def analyse_image(text: np.ndarray, luma: np.ndarray | None, rules: OriginalRules) -> bool:
    """True when the densest strip of the (stable) text mask is long and filled enough to be a line."""
    if luma is not None:
        text = _keep_where(text, luma)
    h, w = text.shape
    seg_h = rules.segment_height
    n = h // seg_h
    if n == 0:
        return False
    points = np.count_nonzero(text[: n * seg_h], axis=1).reshape(n, seg_h).sum(axis=1)
    k = int(np.argmax(points))
    if points[k] == 0:
        return False
    lb, le = _runs(text[k * seg_h : (k + 1) * seg_h].any(axis=0))
    min_len = int(rules.min_text_len * w)
    filled = sum(le) - sum(lb) + len(lb)
    if rules.alignment == "any":
        return filled > min_len
    while len(lb) > 1:
        if filled < min_len:
            return False
        if filled >= rules.text_percent * (le[-1] - lb[0] + 1):
            return True
        if lb[0] * 2 >= w:
            return False
        without_last = abs(le[-2] + lb[0] + 1 - w)
        without_first = abs(le[-1] + lb[1] + 1 - w)
        i = -1 if without_last <= without_first else 0
        filled -= le[i] - lb[i] + 1
        del lb[i], le[i]
    return filled > min_len and lb[0] * 2 < w


# --------------------------------------------------------------------------- comparing moments


def _keep_where(im: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """`im` with every pixel cleared where `condition` is 0."""
    return cv2.bitwise_and(im, im, mask=cv2.compare(condition, 0, cv2.CMP_NE))


def _stable_luma(ref: np.ndarray, other: np.ndarray, rules: OriginalRules) -> np.ndarray:
    """`ref` with every pixel cleared where `other` got clearly darker or brighter."""
    diff = cv2.subtract(other, ref)
    same = cv2.inRange(diff, -rules.max_luminance_down, rules.max_luminance_up)
    return cv2.bitwise_and(ref, ref, mask=same)


def _text_lines(im: np.ndarray, seg_h: int) -> list[tuple[int, int]]:
    """Row ranges of text lines; slivers join their nearest neighbour, gaps up to 8 rows close."""
    lb, le = _row_blocks(im)
    i = 0
    while i < len(lb) and len(lb) > 1:
        if le[i] - lb[i] + 1 <= seg_h:
            join_next = i == 0 or (i < len(lb) - 1 and lb[i + 1] - le[i] <= lb[i] - le[i - 1])
            if join_next:
                del lb[i + 1], le[i]
            else:
                del lb[i], le[i - 1]
            continue
        i += 1
    i = 0
    while i < len(lb) - 1:
        if lb[i + 1] - le[i] - 1 <= 8:
            del lb[i + 1], le[i]
            continue
        i += 1
    return list(zip(lb, le))


def _lines_agree(a: np.ndarray, b: np.ndarray, lines: list[tuple[int, int]], max_error: float) -> bool:
    for top, bottom in lines:
        pa, pb = a[top + 1 : bottom - 1], b[top + 1 : bottom - 1]
        if pa.size == 0:
            return False
        common = cv2.countNonZero(cv2.bitwise_and(pa, pb))
        if common == 0:
            return False
        differ = max(cv2.countNonZero(pa), cv2.countNonZero(pb)) - common
        if differ / common > max_error:
            return False
    return True


def _compare_direct(
    text1: np.ndarray, luma1: np.ndarray | None, edges1: np.ndarray, edges1_alt: np.ndarray,
    text2: np.ndarray, luma2: np.ndarray | None, edges2: np.ndarray, rules: OriginalRules,
) -> bool:
    if luma1 is not None:
        text1 = _keep_where(text1, luma1)
    if luma2 is not None:
        text2 = _keep_where(text2, luma2)
    either = cv2.bitwise_or(text1, text2)
    lines = _text_lines(either, rules.segment_height)
    if not lines:
        return False

    inside2 = cv2.bitwise_and(edges2, either)
    if not (
        _lines_agree(cv2.bitwise_and(edges1, either), inside2, lines, rules.edge_line_error)
        or (
            edges1_alt is not edges1
            and _lines_agree(cv2.bitwise_and(edges1_alt, either), inside2, lines, rules.edge_line_error)
        )
    ):
        return False
    if luma1 is None or luma2 is None:
        return True

    im1 = cv2.bitwise_and(text1, edges1)
    if edges1_alt is not edges1:
        im1 = cv2.bitwise_and(im1, edges1_alt)
    im2 = cv2.dilate(_keep_where(im1, _stable_luma(luma1, luma2, rules)), None)
    im2 = cv2.bitwise_and(cv2.bitwise_and(im2, im1), edges2)
    return _lines_agree(im2, im1, lines, rules.luminance_line_error)


def _brightness(luma: np.ndarray, letters: np.ndarray) -> float:
    """Level (0..255) that the brightest tenth of these pixels reaches: the fill of light letters."""
    return float(np.percentile(luma[letters > 0], 90)) - 255.0


def _new_text_area(
    text: np.ndarray,
    luma: np.ndarray,
    edges: np.ndarray,
    other_text: np.ndarray,
    other_edges: np.ndarray,
    min_brightness: float,
    rules: OriginalRules,
) -> np.ndarray | None:
    """Where `text` holds letters whose edges the other moment does not show, or None."""
    only = cv2.bitwise_and(text, cv2.bitwise_not(cv2.dilate(other_text, np.ones((5, 5), np.uint8))))
    smallest = round(0.0003 * rules.frame_w * rules.frame_h)  # a single letter is larger, most remains of a scene are not
    if cv2.countNonZero(only) < smallest:
        return None
    height = max(3, round(rules.min_symbol_height * rules.frame_h))
    joined = cv2.morphologyEx(only, cv2.MORPH_CLOSE, np.ones((3, height), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    area = np.zeros_like(text)
    for k in range(1, count):
        x, y, w, h = stats[k, :4]
        if h < height or w < height:
            continue
        box = np.s_[y : y + h, x : x + w]
        letters = cv2.bitwise_and(only[box], np.where(labels[box] == k, 255, 0).astype(np.uint8))
        if cv2.countNonZero(letters) < smallest:
            continue
        points = cv2.countNonZero(cv2.bitwise_and(edges[box], letters))
        if points < rules.min_points_number:
            continue
        shared = cv2.countNonZero(cv2.bitwise_and(cv2.bitwise_and(edges[box], other_edges[box]), letters))
        if shared < 0.5 * points and _brightness(luma[box], letters) >= min_brightness:
            area[box] |= letters
    return area if area.any() else None


def _line_change(cur: _Stored, text: np.ndarray, luma: np.ndarray, edges: np.ndarray, rules: OriginalRules):
    """
    (new letters, letters that left) while the rest of the subtitle stays, or None.

    The comparison of whole rows accepts a difference of 30 %, so a short line that joins or leaves
    a long one right next to it goes unnoticed there and would never be read.
    """
    before, now = _keep_where(cur.text, cur.luma), _keep_where(text, luma)
    if not before.any():
        return None
    # Remains of the scene next to the subtitle are seldom as bright as its letters
    min_brightness = 0.8 * _brightness(cur.luma, before)
    added = _new_text_area(now, luma, edges, before, cur.edges, min_brightness, rules)
    removed = _new_text_area(before, cur.luma, cur.edges, now, edges, min_brightness, rules)
    return None if added is None and removed is None else (added, removed)


def _refilter(text: np.ndarray, edges: np.ndarray, lines: list[tuple[int, int]], rules: OriginalRules) -> np.ndarray:
    """Re-apply the text rules inside known lines until stable, then drop lines that are not text."""
    while True:
        before, any_line = text, False
        for top, bottom in lines:
            text, found = second_filtration(text, edges, top, bottom, rules)
            any_line = any_line or found
        if any_line:
            text, _ = _drop_small_symbols(text, rules)
        if np.array_equal(before, text):
            break
    text = text.copy()
    for top, bottom in _text_lines(text, rules.segment_height):
        if not analyse_image(text[top : bottom + 1], None, rules):
            text[top : bottom + 1] = 0
    return text


def _same_subtitle(
    text1: np.ndarray, luma1: np.ndarray | None, edges1: np.ndarray, edges1_alt: np.ndarray,
    text2: np.ndarray, luma2: np.ndarray | None, edges2: np.ndarray, rules: OriginalRules,
) -> bool:
    if _compare_direct(text1, luma1, edges1, edges1_alt, text2, luma2, edges2, rules):
        return True
    lines = _text_lines(cv2.bitwise_or(text1, text2), rules.segment_height)
    clean1 = _refilter(text1 if luma1 is None else _keep_where(text1, luma1), edges1, lines, rules)
    clean2 = _refilter(text2 if luma2 is None else _keep_where(text2, luma2), edges2, lines, rules)
    return _compare_direct(clean1, luma1, edges1, edges1_alt, clean2, luma2, edges2, rules)


# --------------------------------------------------------------------------- frame access


def _analyse_frame(pos_ms: int, bgr: np.ndarray, rules: OriginalRules, scale: float, above: int) -> _FrameData:
    region = bgr[above:]
    work = region if scale == 1.0 else cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    strokes, edges, y = _frame_masks(work, rules)
    h = work.shape[0]
    strokes[h - 2 :] = 0
    text, found = _filter_strokes(strokes, edges, h - rules.segment_height, rules)
    if not found:
        empty = np.zeros_like(y)
        return _FrameData(pos_ms, bgr, False, empty, empty, np.zeros(y.shape, np.int16))
    return _FrameData(pos_ms, bgr, True, text, edges, y.astype(np.int16) + 255)


class _FrameSource:
    """
    Decodes the scan range: crops of the region and what is right above it, without the watermark.

    letter_tracker.py sees every frame first. The subtitles it finds divide the video: `next_free` hands
    out the frames up to the next one of them and then returns None; `take_text` is that subtitle.
    """

    def __init__(self, meta: VideoMetadata, config: ScanConfig, scale: float, overlay: StaticOverlay | None):
        self._cap = cv2.VideoCapture(meta.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Không thể mở video: {meta.path}")
        self._overlay = overlay
        self._fps = meta.fps
        self._frame_ms = max(1, int(round(1000.0 / meta.fps)))
        self._start_ms = max(0, config.start_ms)
        self._end_ms = max(0, config.end_ms)
        self._rect = config.roi.to_pixel_rect(meta.width, meta.height)
        self.above = min(self._rect[1], round(ABOVE * meta.height))
        self._decode_idx = 0
        self._last_pts = -1
        self._shown_until = 0
        self.decoded = 0
        self.pos_ms = self._start_ms  # of the last frame handed out
        self._tracker = LetterTracker(round(meta.height * scale), scale, self.above, config.text_alignment == "any")
        self._waiting: deque[tuple[int, int, np.ndarray]] = deque()  # number, moment, crop
        self._texts: deque[TrackedText] = deque()
        self._text: TrackedText | None = None
        self._ended = False
        if self._start_ms > 0:
            # Land early and step forward: keyframe jumps in cap.set() must not skew timestamps
            self._cap.set(cv2.CAP_PROP_POS_MSEC, max(0, self._start_ms - 1500))
            landed = self._cap.get(cv2.CAP_PROP_POS_FRAMES)
            self._decode_idx = max(0, int(round(landed))) if landed is not None and landed >= 0 else 0

    def close(self) -> None:
        self._cap.release()

    def _read(self) -> tuple[int, np.ndarray] | None:
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return None
            calc = int(round(self._decode_idx * 1000.0 / self._fps))
            pts = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            if pts is not None and pts >= 0.0 and (self._last_pts < 0 or pts > self._last_pts):
                pos = int(round(pts))
            else:
                pos = calc if self._last_pts < 0 else max(self._last_pts + self._frame_ms, calc)
            self._last_pts = pos
            self._decode_idx += 1
            if pos < self._start_ms:
                continue
            if self._end_ms > 0 and pos > self._end_ms:
                return None
            x1, y1, x2, y2 = self._rect
            crop = frame[y1 - self.above : y2, x1:x2].copy()
            if self._overlay is not None:
                self._overlay.erase(crop[self.above :])
            self._shown_until = pos + self._frame_ms
            return pos, crop

    def next_free(self) -> tuple[int, np.ndarray] | None:
        """The next frame that shows none of the subtitles found; None where one of them or the end is reached."""
        tracker = self._tracker
        while self._text is None:
            if self._waiting:
                number, pos, crop = self._waiting[0]
                if self._texts and self._texts[0].first <= number:
                    self._text = self._texts.popleft()
                    while self._waiting and self._waiting[0][0] < self._text.end:
                        self._waiting.popleft()
                    break
                if number < tracker.settled:
                    self._waiting.popleft()
                    self.pos_ms = pos
                    return pos, crop
                if tracker.open_since is not None and tracker.open_since <= number < tracker.decided:
                    self._waiting.popleft()  # shows the subtitle that is still on screen
                    continue
            elif self._ended:
                if self._texts:
                    self._text = self._texts.popleft()
                break
            frame = None if self._ended else self._read()
            if frame is not None:
                self._waiting.append((self.decoded, *frame))
                self.decoded += 1
                tracker.add(*frame)
            elif not self._ended:
                self._ended = True
                tracker.finish(self.end_pos())
            self._texts.extend(tracker.take())
        return None

    @property
    def next_text(self) -> TrackedText | None:
        return self._text

    def take_text(self) -> TrackedText | None:
        text, self._text = self._text, None
        return text

    def end_pos(self) -> int:
        """Moment the last frame of the range stops being shown."""
        return self._shown_until


class _FrameWindow:
    """The frames up to the next subtitle of the source, analysed on worker threads only when asked for."""

    def __init__(
        self, source: _FrameSource, rules: OriginalRules, scale: float, workers: int, pool: ThreadPoolExecutor
    ):
        self._source = source
        self._rules = rules
        self._scale = scale
        self.above = source.above
        self.decoded = 0
        self._raw: OrderedDict[int, tuple[int, np.ndarray]] = OrderedDict()
        self._jobs: dict[int, Future[_FrameData]] = {}
        self.last: int | None = None  # index of the last frame once known
        self._end_ms = 0  # moment that frame leaves the screen
        self._followed: list[_Stored] = []  # finished subtitles whose letters may still be on screen
        self.workers = workers
        self._pool = pool

    def _read(self) -> bool:
        frame = self._source.next_free()
        if frame is None:
            text = self._source.next_text
            self._end_ms = text.start_ms if text is not None else self._source.end_pos()
            return False
        self._raw[self.decoded] = frame
        self.decoded += 1
        return True

    def has(self, idx: int) -> bool:
        while self.last is None and self.decoded <= idx:
            if not self._read():
                self.last = self.decoded - 1
        return self.last is None or idx <= self.last

    def request(self, idx: int) -> None:
        """Start analysing frame idx in the background."""
        if self.has(idx) and idx not in self._jobs:
            pos, bgr = self._raw[idx]
            self._jobs[idx] = self._pool.submit(_analyse_frame, pos, bgr, self._rules, self._scale, self.above)

    def get(self, idx: int) -> _FrameData:
        """Analysed frame; past the end the last frame repeats, as in the original player."""
        if not self.has(idx):
            idx = self.last
        self.request(idx)
        return self._jobs[idx].result()

    def pos(self, idx: int) -> int:
        return self._raw[idx][0]

    def crop(self, idx: int) -> np.ndarray:
        return self._raw[idx][1]

    def end_pos(self) -> int:
        """Moment the last frame stops being shown."""
        return self._end_ms

    def request_stable(self, idx: int) -> None:
        for i in range(idx, idx + self._rules.sub_frame_length):
            self.request(i)

    def stable(self, idx: int) -> tuple[bool, np.ndarray, np.ndarray]:
        """(is text, text mask, luma) of what stays the same in the frames idx .. idx+length-1."""
        length = self._rules.sub_frame_length
        frames = [self.get(i) for i in range(idx, idx + length)]
        text, luma = frames[0].text, frames[0].luma
        if not all(f.found for f in frames):
            return False, text, luma
        for f in frames[1:]:
            text = cv2.bitwise_and(text, f.text)
            luma = _stable_luma(luma, f.luma, self._rules)
        return analyse_image(text, luma, self._rules), text, luma

    def next_possible_start(self, idx: int) -> int:
        """
        First frame from idx on where a subtitle may begin.

        Going backwards through the frames that must all show it: where the common text is lost,
        no subtitle can begin at or before that frame.
        """
        text = luma = None
        for i in range(idx + self._rules.sub_frame_length - 1, idx - 1, -1):
            f = self.get(i)
            if f.found and text is not None:
                text, luma = cv2.bitwise_and(text, f.text), _stable_luma(luma, f.luma, self._rules)
            elif f.found:
                text, luma = f.text, f.luma
            if not f.found or not analyse_image(text, luma, self._rules):
                return i + 1
        return idx

    def skip_rest(self, tick: Callable[[], bool], last_start_ms: int | None) -> None:
        """Pass over the frames that nobody looked at, up to the next subtitle of the source."""
        while self.last is None and tick():
            if last_start_ms is not None and self._source.pos_ms >= last_start_ms:
                return
            self.forget_before(self.decoded)
            self.has(self.decoded)

    def forget_before(self, idx: int) -> None:
        if self.last is not None:
            idx = min(idx, self.last)
        while self._raw and next(iter(self._raw)) < idx:
            old, (_, crop) = self._raw.popitem(last=False)
            self._jobs.pop(old, None)
            for stored in self._followed:
                if stored.gone_at is None and old >= stored.end and stored.presence(crop) < SHOWN:
                    stored.gone_at = old

    def follow(self, stored: _Stored, end: int) -> None:
        """From frame `end` on, which is still held, watch for the first frame without the letters of `stored`."""
        stored.end, stored.gone_at = end, None
        if not any(s is stored for s in self._followed):
            self._followed.append(stored)

    def follow_only(self, stored: _Stored) -> None:
        self._followed = [s for s in self._followed if s is stored]

    def shown_until(self, stored: _Stored, idx: int) -> bool:
        """Whether every frame between the end of `stored` and frame idx shows its letters."""
        if stored.gone_at is not None:
            return stored.gone_at >= idx
        return all(
            stored.presence(crop) >= SHOWN for i, (_, crop) in self._raw.items() if stored.end <= i < idx
        )


# --------------------------------------------------------------------------- the scan


def _find_text_start(
    window: _FrameWindow, fn: int, rules: OriginalRules, tick: Callable[[], bool], last_start_ms: int | None
) -> int | None:
    """Skip quickly over frames without stable text; return where detailed search should begin."""
    half = rules.sub_frame_length // 2
    first, second = half - 1, 2 * half - 1
    while window.has(fn):
        if not tick():
            return None
        if last_start_ms is not None and window.pos(fn) >= last_start_ms:
            return None
        for ahead in range(window.workers + 1):
            window.request(fn + first + ahead * half)
        a = window.get(fn + first)
        if not a.found:
            fn += half
        else:
            b = window.get(fn + second)
            if not b.found:
                fn += 2 * half
            else:
                text = cv2.bitwise_and(a.text, b.text)
                luma = _stable_luma(a.luma, b.luma, rules)
                ok = analyse_image(text, luma, rules)
                for i in (first + (second - first) // 2, *range(first + 1, second)):  # the middle one rules out most
                    if not ok:
                        break
                    f = window.get(fn + i)
                    if f.found:
                        text = cv2.bitwise_and(text, f.text)
                        luma = _stable_luma(luma, f.luma, rules)
                    ok = f.found and analyse_image(text, luma, rules)
                if ok:
                    return fn
                fn += half
        window.forget_before(fn)
    return None


def _change_offset(
    window: _FrameWindow, fn: int, cur: _Stored, prev_edges: np.ndarray, rules: OriginalRules
) -> int:
    """How many frames after fn still show subtitle `cur` before the next one replaces it."""
    length = rules.sub_frame_length
    frames = [window.get(fn + i) for i in range(length)]
    for offset in range(length - 1):
        frame = frames[offset]
        before = prev_edges if offset == 0 else frames[offset - 1].edges
        if _same_subtitle(cur.text, cur.luma, cur.edges, before, frame.text, None, frame.edges, rules):
            continue
        text, luma = frame.text, frame.luma
        for later in frames[offset + 1 : length - 1]:
            text = cv2.bitwise_and(text, later.text)
            luma = _stable_luma(luma, later.luma, rules)
        if not _same_subtitle(cur.text, cur.luma, cur.edges, before, text, luma, frame.edges, rules):
            return offset
    return length - 1


def _line_change_offset(window: _FrameWindow, fn: int, cur: _Stored, removed: np.ndarray, rules: OriginalRules) -> int:
    """How many frames after fn still show the letters that leave."""
    letters = cv2.bitwise_and(cur.edges, removed)
    points = cv2.countNonZero(letters)
    for offset in range(rules.sub_frame_length - 1):
        if cv2.countNonZero(cv2.bitwise_and(letters, window.get(fn + offset).edges)) < 0.5 * points:
            return offset
    return rules.sub_frame_length - 1


def _vanish_offset(
    window: _FrameWindow, fn: int, cur: _Stored, prev_edges: np.ndarray, rules: OriginalRules
) -> int:
    """How many frames after fn still show subtitle `cur` before it disappears."""
    before = prev_edges
    for offset in range(rules.sub_frame_length - 1):
        edges = window.get(fn + offset).edges
        same = _same_subtitle(cur.text, cur.luma, cur.edges, before, cur.text, cur.luma, edges, rules)
        if not same:
            common = cv2.bitwise_and(edges, cur.edges)
            same = _same_subtitle(cur.text, cur.luma, cur.edges, before, cur.text, cur.luma, common, rules)
        if not same:
            return offset
        before = edges
    return rules.sub_frame_length - 1


def _same_stored(a: _Stored, b: _Stored, rules: OriginalRules) -> bool:
    return (
        _same_subtitle(a.text, a.luma, a.edges, a.edges, b.text, b.luma, b.edges, rules)
        and _line_change(a, b.text, b.luma, b.edges, rules) is None
    )


def _skip_unchanged(window: _FrameWindow, fn: int, cur: _Stored, prev_edges: np.ndarray, rules: OriginalRules) -> int:
    """
    Next frame that needs a look while `cur` plainly stays on screen; fn when it needs the detailed one.

    A subtitle lasts sub_frame_length frames or more, so looking at every half of that length can
    not miss one. The empty frames between two equal subtitles may be fewer: every crop is checked for
    the letters. Whenever anything differs, the frames in between are analysed one by one.
    """
    step = rules.sub_frame_length // 2
    if not window.has(fn + step) or any(cur.presence(window.crop(i)) < SHOWN for i in range(fn, fn + step + 1)):
        return fn
    window.request(fn)
    window.request(fn + step)
    a, b = window.get(fn), window.get(fn + step)
    if not (a.found and b.found):
        return fn
    text, luma = cv2.bitwise_and(a.text, b.text), _stable_luma(a.luma, b.luma, rules)
    if (
        not analyse_image(text, luma, rules)
        or not _same_subtitle(cur.text, cur.luma, cur.edges, prev_edges, text, luma, b.edges, rules)
        or _line_change(cur, text, luma, b.edges, rules) is not None
    ):
        return fn
    cur.luma = _stable_luma(cur.luma, luma, rules)
    cur.darken_between([window.crop(i) for i in range(fn, fn + step)], a.luma, b.luma)
    return fn + step


def _same_by_edges(cur: _Stored, prev: _Stored, rules: OriginalRules) -> bool:
    """Is a too short piece the tail of the previous subtitle? Tolerates extra background edges."""

    def check(prev_edges: np.ndarray, cur_edges: np.ndarray) -> bool:
        return _same_subtitle(cur.text, cur.luma, prev_edges, prev_edges, cur.text, cur.luma, cur_edges, rules)

    common = cv2.bitwise_and(cur.edges, prev.edges)
    return check(prev.edges, cur.edges) or check(prev.edges, common) or check(common, cur.edges)


def _scan_range(
    meta: VideoMetadata,
    config: ScanConfig,
    progress_cb: Callable[[int, int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    last_start_ms: int | None = None,
    workers: int = 1,
    overlay: StaticOverlay | None = None,
) -> Iterator[CandidateSegment]:
    """
    Scan config.start_ms .. config.end_ms in this process.

    With last_start_ms the scan ends early: as soon as every subtitle that starts before that
    moment is complete.
    """
    scale = min(1.0, MAX_WORK_WIDTH / max(1, meta.width), MAX_WORK_HEIGHT / max(1, meta.height))
    rules = OriginalRules(
        frame_w=round(meta.width * scale), frame_h=round(meta.height * scale), alignment=config.text_alignment
    )
    scan_start = max(0, config.start_ms)
    scan_end = meta.duration_ms if config.end_ms <= 0 else min(meta.duration_ms or config.end_ms, config.end_ms)
    total_ms = max(1, scan_end - scan_start)
    t0 = time.perf_counter()
    last_report = 0.0
    cancelled = False

    def tick() -> bool:
        """Report progress; False when the user cancelled."""
        nonlocal last_report, cancelled
        if should_cancel and should_cancel():
            cancelled = True
            return False
        now = time.perf_counter()
        if progress_cb and now - last_report >= 0.25:
            last_report = now
            done = min(total_ms, max(0, source.pos_ms - scan_start))
            progress_cb(done, total_ms, source.decoded / max(1e-3, now - t0))
        return True

    last_end_ms = -1
    last_text: TrackedText | None = None

    def segment(
        raw: np.ndarray, darkest: np.ndarray, start: int, end: int, continues: bool = False, **more
    ) -> CandidateSegment:
        nonlocal last_end_ms
        seen_until = max(last_end_ms, last_text.seen_until_ms if last_text is not None else -1)
        continues = continues or (seen_until >= 0 and start - seen_until <= 1500.0 / meta.fps)
        last_end_ms = end
        above, crop = source.above, raw[source.above :]
        return CandidateSegment(
            start,
            end,
            apply_kmeans_text_filter(crop, config.kmeans_clusters) if config.use_kmeans_filter else crop,
            raw_crop_bgr=crop,
            darkest_crop_bgr=darkest[above:],
            above_bgr=(raw[:above], darkest[:above]) if above else None,
            continues=continues,
            **more,
        )

    source = _FrameSource(meta, config, scale, overlay)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vsf-frame")
    try:
        while not cancelled:
            window = _FrameWindow(source, rules, scale, workers, pool)
            if window.has(rules.sub_frame_length - 1):
                yield from _scan_between(window, rules, segment, tick, last_start_ms)
            window.skip_rest(tick, last_start_ms)
            text = source.take_text()
            if text is None or (last_start_ms is not None and max(text.start_ms, source.pos_ms) >= last_start_ms):
                break
            yield segment(text.raw, text.darkest, text.start_ms, text.end_ms, letters=text.letters)
            last_text = text
        if progress_cb and not cancelled:
            progress_cb(total_ms, total_ms, source.decoded / max(1e-3, time.perf_counter() - t0))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        source.close()


def _scan_between(
    window: _FrameWindow,
    rules: OriginalRules,
    segment: Callable[..., CandidateSegment],
    tick: Callable[[], bool],
    last_start_ms: int | None,
) -> Iterator[CandidateSegment]:
    """Subtitles by the rules of the C++ code in the frames of `window`."""
    length = rules.sub_frame_length
    last_segment: _Stored | None = None

    def store(text: np.ndarray, frame: _FrameData, luma: np.ndarray, alt_bgr: np.ndarray | None = None) -> _Stored:
        return _Stored(text, frame.edges, luma, frame.bgr, alt_bgr=alt_bgr, above=window.above)

    def segments(stored: _Stored, begin: int, start: int, end: int) -> Iterator[CandidateSegment]:
        """Final check that stable strokes still look like text, then the segment that starts at frame `begin`."""
        nonlocal last_segment
        _, is_text = _filter_strokes(_keep_where(stored.text, stored.luma), stored.edges, stored.text.shape[0] - 1, rules)
        if not is_text:
            return
        yield segment(
            stored.bgr,
            stored.darkest if stored.darkest is not None else stored.bgr,
            start,
            end,
            continues=last_segment is not None and window.shown_until(last_segment, begin),
            alt_raw_crops=[stored.alt_bgr[window.above :]] if stored.alt_bgr is not None else [],
        )
        last_segment = stored
        window.follow_only(stored)

    cancelled = False
    fn: int | None = 0
    while fn is not None and not cancelled:
        fn = _find_text_start(window, fn, rules, tick, last_start_ms)
        if fn is None:
            break

        search_start = fn
        cur: _Stored | None = None  # subtitle on screen now
        begin = end = -1  # its first frame; frames up to `end` are already accounted for
        begin_ms = 0
        prev: _Stored | None = None  # finished subtitle, held back in case the next one continues it
        prev_begin = prev_begin_ms = prev_end_ms = 0
        prev_edges = window.get(fn).edges
        look_closely_until = 0

        while True:
            if not tick():
                cancelled = True
                break
            at_end = not window.has(fn)
            if cur is None and fn > end and not at_end:
                start = window.next_possible_start(fn)
                if start > fn:
                    fn = start
                    if fn - search_start >= length:
                        break
                    continue
            settled = cur is not None and fn > end and fn - begin > length and not at_end
            if settled and fn >= look_closely_until and window.pos(fn) - begin_ms > FADE_MS:
                ahead = _skip_unchanged(window, fn, cur, prev_edges, rules)
                if ahead > fn:
                    prev_edges = window.get(fn).edges
                    fn = ahead
                    window.forget_before(fn)
                    continue
                look_closely_until = fn + length // 2
            for i in range(length + window.workers):
                window.request(fn + i)
            is_text, text, luma = window.stable(fn)
            frame = window.get(fn)
            line_change = None
            if fn == begin:
                cur = store(text, frame, luma)
            if cur is not None and fn - begin + 1 == length:
                cur.alt_bgr = frame.bgr

            if fn > end and is_text and not at_end:
                if cur is None:
                    begin = end = fn
                    begin_ms = frame.pos_ms
                    cur = store(text, frame, luma)
                elif _same_subtitle(
                    cur.text, cur.luma, cur.edges, prev_edges, text, luma, frame.edges, rules
                ) and (
                    fn - begin < 3 or (line_change := _line_change(cur, text, luma, frame.edges, rules)) is None
                ):
                    if fn - begin + 1 == 3:
                        cur = store(text, frame, luma)  # past any fade-in
                    cur.luma = _stable_luma(cur.luma, frame.luma, rules)
                    cur.darken(frame.bgr, frame.luma, frame.pos_ms - begin_ms)
                elif line_change is not None and fn - begin < length:
                    # Still appearing: too short to be a subtitle of its own, so the start stays
                    cur = store(text, frame, luma, cur.alt_bgr)
                else:
                    continues_prev = prev is not None and _same_stored(prev, cur, rules)
                    if not continues_prev:
                        if prev is not None:
                            yield from segments(prev, prev_begin, prev_begin_ms, prev_end_ms)
                        prev_begin, prev_begin_ms = begin, begin_ms
                    same_rows = line_change is not None
                    added, removed = line_change or _line_change(cur, text, luma, frame.edges, rules) or (None, None)
                    if fn <= begin + 1 or added is not None:
                        offset = 0  # the new letters are already there
                    elif same_rows:
                        offset = _line_change_offset(window, fn, cur, removed, rules)
                    else:
                        offset = _change_offset(window, fn, cur, prev_edges, rules)
                    change = window.get(fn + offset)
                    prev_end_ms = change.pos_ms
                    if fn + offset - prev_begin >= length:
                        if not continues_prev:
                            prev = cur
                    else:
                        prev = None
                    begin = end = fn + offset
                    begin_ms = change.pos_ms
                    if prev is not None:
                        window.follow(prev, begin)
                    # Replaced by the stable images as soon as the scan reaches frame `begin`
                    cur = store(text, frame, luma)
            elif fn > end:
                if cur is not None:
                    if prev is not None and _same_stored(prev, cur, rules):
                        cur, begin, begin_ms, prev = prev, prev_begin, prev_begin_ms, None
                    if at_end:
                        end, end_ms = fn - 1, window.end_pos()
                    else:
                        offset = _vanish_offset(window, fn, cur, prev_edges, rules)
                        end, end_ms = fn + offset - 1, window.get(fn + offset).pos_ms
                    if end - begin + 1 < length and prev is not None and _same_by_edges(cur, prev, rules):
                        cur, begin, begin_ms, prev = prev, prev_begin, prev_begin_ms, None
                    if prev is not None:
                        yield from segments(prev, prev_begin, prev_begin_ms, prev_end_ms)
                    if end - begin + 1 >= length:
                        window.follow(cur, end + 1)
                        yield from segments(cur, begin, begin_ms, end_ms)
                cur = prev = None
                begin = -1
                if at_end:
                    fn = None
                    break
                if fn > end and fn - search_start >= length:
                    break

            # A new subtitle that belongs to the next range is established: ours are complete
            if last_start_ms is not None and cur is not None and begin_ms >= last_start_ms and fn - begin >= length:
                if prev is not None:
                    yield from segments(prev, prev_begin, prev_begin_ms, prev_end_ms)
                fn = None
                break

            prev_edges = frame.edges
            fn += 1
            window.forget_before(fn)


# --------------------------------------------------------------------------- several processes

CHUNK_MS = 60_000
_LEAD_MS = 2_000  # each chunk starts early so a subtitle at its border is seen from its first frame
_worker_shared: dict = {}


def _scan_processes() -> int:
    return workload.worker_count()


def _init_worker(cancel, done_ms, overlay: StaticOverlay | None) -> None:
    cv2.setNumThreads(1)
    workload.lower_process_priority()
    _worker_shared.update(cancel=cancel, done_ms=done_ms, overlay=overlay)


def _scan_chunk(
    meta: VideoMetadata, config: ScanConfig, index: int, first_start_ms: int, last_start_ms: int | None
) -> list[CandidateSegment]:
    """Subtitles whose first frame lies in [first_start_ms, last_start_ms)."""
    cancel, done_ms = _worker_shared["cancel"], _worker_shared["done_ms"]
    size = (last_start_ms if last_start_ms is not None else first_start_ms + CHUNK_MS) - first_start_ms

    def progress(done: int, _total: int, _fps: float) -> None:
        done_ms[index] = min(size, max(0, config.start_ms + done - first_start_ms))

    segments = _scan_range(
        meta, config, progress, cancel.is_set, last_start_ms, overlay=_worker_shared["overlay"]
    )
    return [
        s for s in segments if s.start_ms >= first_start_ms and (last_start_ms is None or s.start_ms < last_start_ms)
    ]


def _scan_parallel(
    meta: VideoMetadata,
    config: ScanConfig,
    scan_end: int,
    processes: int,
    progress_cb: Callable[[int, int, float], None] | None,
    should_cancel: Callable[[], bool] | None,
    overlay: StaticOverlay | None,
) -> Iterator[CandidateSegment]:
    """Scan chunks of the video in separate processes and hand the segments over in order."""
    begin = max(0, config.start_ms)
    total_ms = max(1, scan_end - begin)
    starts = list(range(begin, scan_end, CHUNK_MS))
    ctx = multiprocessing.get_context("spawn")  # the only method on Windows, and safe next to Qt threads
    cancel, done_ms = ctx.Event(), ctx.Array("q", len(starts))
    # Each process has its own decoder; together they may use all cores, or one each when sharing the computer
    decoders = 1 if config.share_cpu else max(1, (os.cpu_count() or 2) // processes)
    pool = ProcessPoolExecutor(processes, mp_context=ctx, initializer=_init_worker, initargs=(cancel, done_ms, overlay))
    t0 = time.perf_counter()

    def report() -> None:
        if progress_cb:
            done = min(total_ms, sum(done_ms[:]))
            progress_cb(done, total_ms, done * meta.fps / 1000.0 / max(1e-3, time.perf_counter() - t0))

    try:
        jobs: list[Future[list[CandidateSegment]]] = []
        last_end = -1
        for i in range(len(starts)):
            while len(jobs) < min(len(starts), i + processes + 1):  # stay only a little ahead of the reader
                k = len(jobs)
                last_start = starts[k + 1] if k + 1 < len(starts) else None
                chunk_cfg = replace(config, start_ms=max(begin, starts[k] - _LEAD_MS))
                with workload.decoder_threads(decoders):  # submit() starts the processes
                    jobs.append(pool.submit(_scan_chunk, meta, chunk_cfg, k, starts[k], last_start))
            while True:
                if should_cancel and should_cancel():
                    return
                try:
                    segments = jobs[i].result(timeout=0.25)
                    break
                except FutureTimeout:
                    report()
            jobs[i] = None  # type: ignore[call-overload]  # its crops are no longer needed
            for seg in segments:
                if seg.end_ms <= last_end:
                    continue
                seg.start_ms = max(seg.start_ms, last_end)
                last_end = seg.end_ms
                yield seg
        if progress_cb:
            progress_cb(total_ms, total_ms, total_ms * meta.fps / 1000.0 / max(1e-3, time.perf_counter() - t0))
    finally:
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)


def iter_original_segments(
    video_path: str | Path,
    config: ScanConfig,
    progress_cb: Callable[[int, int, float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    overlay: StaticOverlay | None = None,
) -> Iterator[CandidateSegment]:
    """
    Stream subtitle segments of config.roi; same contract as detector.iter_subtitle_segments.

    `overlay` (static_overlay.learn_static_overlay) is taken out of every frame before anything looks at it.
    """
    meta = probe_video(video_path)
    scan_end = meta.duration_ms if config.end_ms <= 0 else min(meta.duration_ms or config.end_ms, config.end_ms)
    processes = _scan_processes()
    if config.share_cpu:
        processes = min(processes, workload.worker_count(share_cpu=True))
    if processes > 1 and scan_end - max(0, config.start_ms) > 2 * CHUNK_MS:
        yield from _scan_parallel(meta, config, scan_end, processes, progress_cb, should_cancel, overlay)
    else:
        yield from _scan_range(meta, config, progress_cb, should_cancel, workers=processes, overlay=overlay)

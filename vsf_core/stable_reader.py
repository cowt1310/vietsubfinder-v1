"""
Reads Vietnamese subtitle lines from what stayed the same on screen for the whole cue.

Used with the detector of original_detector.py, which hands over the darkest value every pixel had
while the cue was visible: bright text keeps its colour, a moving scene behind it turns dark.
What is still bright and touches the image border is background too, because letters are closed
in by their outline; it is painted black before reading.

Every line is read twice: by AsterNet (complete Vietnamese accents, but it turns Chinese or a
picture into random Latin letters) and by the multilingual PP-OCR recognizer (knows Chinese, loses
some Vietnamese accents). Where both see the same letters the line is certain; a Chinese line is
left out; a line only one of them can read keeps a low confidence so the user can review it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import partial
import re
import threading
import unicodedata
from typing import Callable

import cv2
import numpy as np
from rapidocr import RapidOCR

from vsf_core.cleaner import _VI_SYLLABLE_RE
from vsf_core.vi_recognizer import VietnameseLineRecognizer
from vsf_core.vi_spelling import Speller, unknown_words

DETECT_MAX_SIDE = 1280
AGREE = 0.6  # share of equal letters from which two readings are the same line
# Subtitles are drawn at (nearly) full brightness in some colour, translucent watermarks are not
FAINT = 170
CLUELESS = 0.8  # confidence below which readings that contradict each other mean that there is no text
DOUBTFUL_CONFIDENCE = 0.5  # shown as "needs review" in the table
_END_MARKS = re.compile(r"[\s.,:;!?…]*$")
FAINT_CONFIDENCE = 0.46  # readable, but dim like a watermark
Box = tuple[int, int, int, int]  # x1, y1, x2, y2
_QUIET = {"Global.log_level": "error", "Global.use_cls": False}
_STRAY_MARKS = "/\\|\"[]{}<>_*=~^`"
_WIDE_MARKS = str.maketrans("，。：；！？", ",.:;!?")


@dataclass(slots=True)
class LineRead:
    text: str
    confidence: float
    box: Box = (0, 0, 0, 0)
    log_probs: np.ndarray | None = field(default=None, repr=False, compare=False)  # of the recognizer
    foreign: bool = False  # Chinese, Japanese or Korean: no part of the subtitle, but it changes when the speaker goes on


def original_lines(foreign: list[LineRead], lines: list[LineRead]) -> list[LineRead]:
    """Those of `foreign`, each text once, that can be what `lines` translate: smaller ones are pieces of the scene."""
    heights = [line.box[3] - line.box[1] for line in lines]
    least = 0.6 * min(heights, default=0)
    return list({line.text: line for line in foreign if line.box[3] - line.box[1] >= least}.values())


def remove_border_background(bgr: np.ndarray) -> np.ndarray:
    """Paint bright areas that reach the image border black; outlined letters never do."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bright = (gray > 0.6 * float(np.percentile(gray, 98))).astype(np.uint8)
    framed = cv2.copyMakeBorder(bright, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    _, labels = cv2.connectedComponents(framed, connectivity=4)
    out = bgr.copy()
    out[(labels == labels[0, 0])[1:-1, 1:-1]] = 0
    return out


def keep_bright(bgr: np.ndarray) -> np.ndarray:
    """Fade out everything dimmer than a subtitle, so that a watermark on the same row cannot mix with it."""
    value = cv2.max(cv2.max(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])
    if np.count_nonzero(value >= 200) < 0.005 * value.size:  # nothing here is as bright as a normal subtitle
        return bgr
    out = bgr.copy()
    out[value <= 120] = 0
    between = (value > 120) & (value < 180)
    share = (value[between].astype(np.float32) - 120.0) / 60.0
    out[between] = np.rint(bgr[between] * share[:, None]).astype(np.uint8)
    return out


def clean_line(picture: np.ndarray, box: Box) -> np.ndarray:
    """
    The letters in `box` on black.

    What reaches the edge of the box is background, except a dot or accent that lies free in the
    picture and is only touched by the edge ("bị" would become "bi").
    """
    x1, y1, x2, y2 = box
    height = y2 - y1
    line = keep_bright(remove_border_background(picture[y1:y2, x1:x2]))
    brightest = float(np.percentile(line.max(axis=2), 99))
    if brightest == 0:
        return line
    above, below = max(0, y1 - int(0.3 * height)), min(picture.shape[0], y2 + int(0.3 * height))
    around = keep_bright(picture[above:below, x1:x2])
    value = around.max(axis=2)
    bright = (value > 0.6 * brightest).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    top, bottom = y1 - above, y2 - above
    share_inside = np.bincount(labels[top:bottom].ravel(), minlength=count) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        cut = (y <= top or y + h >= bottom) and share_inside[i] >= 0.3
        free = x > 0 and y > 0 and x + w < x2 - x1 and y + h < below - above
        if cut and free and max(w, h) <= 0.3 * height and area >= 0.5 * w * h:
            dot = labels == i
            if value[dot].max() >= 0.85 * brightest:
                near = cv2.dilate(dot.astype(np.uint8), np.ones((5, 5), np.uint8))[top:bottom] > 0
                line[near] = np.maximum(line[near], around[top:bottom][near])
    return line


def with_end_dots(picture: np.ndarray, box: Box) -> Box:
    """
    `box`, made wider when its right edge cuts an ellipsis.

    The dots are too small for the text detector, and one that touches the edge is taken for background:
    "Ta..." would be read as "Ta..", "Ta." or "Ta". Two equal dots side by side on the row are no accident.
    """
    x1, y1, x2, y2 = box
    height = y2 - y1
    left, right = max(x1, x2 - height), min(picture.shape[1], x2 + round(1.2 * height))
    value = picture[y1:y2, left:right].max(axis=2)
    brightest = float(np.percentile(picture[y1:y2, x1:x2].max(axis=2), 99))
    if brightest == 0:
        return box
    bright = (value > 0.6 * brightest).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    dots: list[tuple[int, int, int]] = []  # x, y and size, from left to right
    for x, y, w, h, area in sorted(stats[1:].tolist()):
        size = max(w, h)
        if not (0.06 * height <= size <= 0.25 * height and min(w, h) >= 0.6 * size and area >= 0.6 * w * h):
            continue
        if y + 0.5 * h < 0.5 * height or x == 0 or x + w == right - left or y + h == height:
            continue
        slack = max(2.0, 0.35 * size)
        before = [d for d in dots if abs(d[1] - y) <= slack and abs(d[2] - size) <= slack]
        dots.append((x, y, size))
        if before and x - (before[-1][0] + before[-1][2]) <= 2 * size:
            first, end = before[-1][0] + left, x + w + left
            if first <= x2 + 0.3 * height and end + size > x2:
                x2 = min(picture.shape[1], end + max(size, 3))
    return x1, y1, x2, y2


def trim_sides(line: np.ndarray) -> np.ndarray:
    """Cut off the empty ends of a cleaned line: AsterNet garbles a short text in a wide empty strip."""
    value = line.max(axis=2)
    bright = value >= max(60.0, 0.7 * float(np.percentile(value, 99.5)))
    columns = np.flatnonzero(np.count_nonzero(bright, axis=0) >= 2)
    if columns.size == 0:
        return line
    margin = round(0.3 * line.shape[0])
    return line[:, max(0, int(columns[0]) - margin) : int(columns[-1]) + 1 + margin]


def _variations(line: np.ndarray) -> list[np.ndarray]:
    """The same line in slightly different positions and widths: a wrong accent rarely survives all of them."""
    height, width = line.shape[:2]
    pad = max(1, height // 12)

    def narrow(share: float) -> np.ndarray:
        return cv2.resize(line, (max(8, int(share * width)), height), interpolation=cv2.INTER_AREA)

    def framed(image: np.ndarray, top: int, bottom: int) -> np.ndarray:
        return cv2.copyMakeBorder(image, top, bottom, 0, 0, cv2.BORDER_CONSTANT)

    return [framed(line, pad, 0), framed(line, 0, pad), narrow(0.94), narrow(0.88), framed(narrow(0.88), pad, pad)]


def _single_rows(ink: np.ndarray, top: int, bottom: int) -> list[tuple[int, int]]:
    """Split rows that touch: hardly anything is between them, while the middle of one row is full of letters."""
    height = bottom - top
    first, last = top + round(0.3 * height), top + round(0.7 * height)
    if not top < first < last < bottom:
        return [(top, bottom)]
    peaks = ink[top:first].max(), ink[last:bottom].max()
    low = ink[first:last].min()
    if low > 0.1 * min(peaks):
        return [(top, bottom)]
    # A thin line of the scene can go through the gap between them, and it is not equally wide everywhere
    empty = np.flatnonzero(ink[first:last] <= max(low, 0.02 * max(peaks)))
    valleys = [v for v in np.split(empty, np.flatnonzero(np.diff(empty) > 1) + 1) if ink[first + v].min() == low]
    valley = first + min(valleys, key=lambda v: abs(v.mean() - 0.5 * (last - first)))
    above, below = int(valley[0]), int(valley[-1]) + 1
    if below - above < 0.1 * height:
        above = below = (above + below) // 2
    return _single_rows(ink, top, above) + _single_rows(ink, below, bottom)


def _with_accents(parts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Join accents and dots, which stand a few pixels above and below their letters, with the row they belong to."""
    parts = list(parts)
    while True:
        gaps = []
        for i, j in zip(range(len(parts) - 1), range(1, len(parts))):
            small, large = sorted(bottom - top for top, bottom in (parts[i], parts[j]))
            gap = parts[j][0] - parts[i][1]
            # What begins at the edge may be the rest of a line that the region cuts
            cut = parts[i][0] == 0 and parts[i][1] == small
            if small < (0.3 if cut else 0.6) * large and gap <= 0.2 * large:
                gaps.append((gap, i))
        if not gaps:
            return parts
        _, i = min(gaps)
        parts[i : i + 2] = [(parts[i][0], parts[i + 1][1])]


def rows_of_letters(letters: np.ndarray, shape: tuple[int, ...]) -> list[Box]:
    """Boxes around the rows of a letter mask, in the coordinates of a picture with this shape."""
    height, width = letters.shape
    across, down = shape[1] / width, shape[0] / height
    ink = np.count_nonzero(letters, axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], ink > 0, [False]])))
    boxes = []
    rows = _with_accents([part for a, b in zip(edges[::2], edges[1::2]) for part in _single_rows(ink, int(a), int(b))])
    for (top, bottom), (_, above), (below, _) in zip(rows, [(0, 0), *rows], [*rows[1:], (height, height)]):
        columns = np.flatnonzero(letters[top:bottom].any(axis=0))
        pad = 0.25 * (bottom - top)
        if (bottom - top) * down < 10:
            continue
        # Room for an ellipsis, whose dots are too small to be taken for letters
        side = 0.6 * (bottom - top)
        x1, x2 = (int(columns[0]) - side) * across, (int(columns[-1]) + 1 + side) * across
        y1, y2 = max(above, top - pad), min(below, bottom + pad)
        if y1 > top - pad or y2 < bottom + pad:  # another row is close: at least no letter may touch the edge
            first, last = _reach_of_row(letters, top, bottom)
            y1 = y1 if first > y1 else first - 0.08 * (bottom - top)
            y2 = y2 if last < y2 else last + 0.08 * (bottom - top)
        y1, y2 = y1 * down, y2 * down
        boxes.append((max(0, int(x1)), max(0, int(y1)), min(shape[1], round(x2)), min(shape[0], round(y2))))
    return boxes


def _reach_of_row(letters: np.ndarray, top: int, bottom: int) -> tuple[int, int]:
    """The first row and the one after the last that the letters of the row top..bottom reach, with their tails."""
    start = max(0, top - (bottom - top) // 2)
    part = letters[start : bottom + (bottom - top) // 2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
    inside = np.bincount(labels[top - start : bottom - start].ravel(), minlength=count)
    y, h, area = stats[:, cv2.CC_STAT_TOP], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    # What goes on beyond the part is a stroke that joins two rows
    own = (inside >= 0.5 * area) & (y > 0) & (y + h < len(part))
    own[0] = False
    if not own.any():
        return top, bottom
    return min(top, start + int(y[own].min())), max(bottom, start + int((y + h)[own].max()))


def _with_overlooked(rows: list[Box], seen: list[Box]) -> list[Box]:
    """`rows` and those of `seen` that none of them covers from end to end: short words escape the text detector."""
    for box in seen:
        covered = [r for r in rows if _shared(r[1], r[3], box[1], box[3]) > 0.5]
        width = sum(max(0, min(r[2], box[2]) - max(r[0], box[0])) for r in covered)
        if width < 0.85 * (box[2] - box[0]):
            inside = [r for r in covered if r[0] < box[2] and r[2] > box[0]]
            rows = [r for r in rows if r not in inside] + [box]
    return rows


def _is_cjk(ch: str) -> bool:
    return "\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af"


def letters_of(text: str) -> str:
    """Letters and digits only, small and without accents."""
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in plain if c.isalnum())


def agreement(a: str, b: str) -> float:
    """0..1: how far two readings consist of the same letters, accents aside."""
    a, b = letters_of(a), letters_of(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def is_foreign_line(cross: LineRead) -> bool:
    """The multilingual recognizer is sure that this line is Chinese, Japanese or Korean."""
    cjk = sum(map(_is_cjk, cross.text))
    if cjk == 0 or cross.confidence < 0.6:
        return False
    # A faint watermark behind the line may add Latin letters, never whole CJK words
    return cjk >= 2 or cjk >= 0.5 * len(letters_of(cross.text))


def reconcile(text: str, cross: str) -> str:
    """Correct what AsterNet is known to get wrong, using the second reading of the same line."""
    cross = cross.translate(_WIDE_MARKS)
    for mark in _STRAY_MARKS:
        if mark not in cross:
            text = text.replace(mark, "")
    for mark in ",.:;":  # both see the real ones; a speck between two words is not one
        if mark not in cross:
            text = text.replace(mark, " ")
    text = " ".join(text.split())

    # AsterNet writes the common "người" for "ngươi". The other recognizer has no "ờ" at all: it
    # drops that letter, so an "ơ" in its reading means there is no tone mark in the picture.
    words, others = text.split(), cross.split()
    if len(words) == len(others):
        for i, (word, other) in enumerate(zip(words, others)):
            if "ườ" in word.lower() and "ươ" in other.lower():
                words[i] = word.replace("ờ", "ơ").replace("Ờ", "Ơ")
        text = " ".join(words)

    end = _END_MARKS.search(cross).group().strip().replace("…", "...")
    return _END_MARKS.sub("", text) + end


def vote(readings: list[LineRead], cross: str) -> LineRead:
    """Word by word the spelling most readings agree on, among readings that fit the second recognizer."""
    best = max(readings, key=lambda r: (round(agreement(r.text, cross), 1), -unknown_words(r.text), r.confidence))
    words = best.text.split()
    peers = [
        r for r in readings if len(r.text.split()) == len(words) and (r is best or agreement(r.text, best.text) >= 0.8)
    ]
    for i, word in enumerate(words):
        score: dict[str, float] = {}
        for r in peers:
            w = r.text.split()[i]
            score[w] = score.get(w, 0.0) + r.confidence
        top = max(score, key=lambda w: score[w])
        words[i] = top
    return LineRead(" ".join(words), best.confidence)


def decide_line(
    readings: list[LineRead],
    cross: LineRead,
    min_confidence: float,
    faint: bool = False,
    respell: Callable[[str, list[LineRead]], str] | None = None,
) -> LineRead | None:
    """One line from several AsterNet readings and the multilingual one; None when it is no Vietnamese text."""
    if is_foreign_line(cross):
        return None
    readings = [r for r in readings if r.text.strip()] or [LineRead("", 0.0)]
    best = vote(readings, cross.text)
    if agreement(best.text, cross.text) >= AGREE:
        text = best.text
        if respell is not None:
            text = respell(text, [r for r in readings if agreement(r.text, text) >= 0.8])
        text = reconcile(text, cross.text)
        confidence = FAINT_CONFIDENCE if faint else max(best.confidence, cross.confidence)
        # One or two letters are easily seen in a picture ("Ừ" is a real line too): let the user judge
        if len(letters_of(text)) <= 2 and min(best.confidence, cross.confidence) < 0.8:
            plausible = _VI_SYLLABLE_RE.match(letters_of(text)) is not None
            return LineRead(text, DOUBTFUL_CONFIDENCE) if plausible and not faint else None
        return LineRead(text, confidence) if letters_of(text) else None
    if faint or any(map(_is_cjk, cross.text)):
        return None
    # Only one of them can read it: keep a sentence the user can still judge, drop random marks
    sure = max(readings, key=lambda r: r.confidence)
    if sure.confidence >= max(0.9, min_confidence) and len(letters_of(sure.text)) >= 3:
        return LineRead(sure.text, DOUBTFUL_CONFIDENCE)
    if cross.confidence >= max(0.85, min_confidence) and len(letters_of(cross.text)) >= 5:
        return LineRead(cross.text, DOUBTFUL_CONFIDENCE)
    return None


def _shared(a1: int, a2: int, b1: int, b2: int) -> float:
    """Share of the shorter of two spans that lies inside the other one."""
    return max(0, min(a2, b2) - max(a1, b1)) / max(1, min(a2 - a1, b2 - b1))


def _nearly_equal(a: Box, b: Box) -> bool:
    slack = 0.15 * (b[3] - b[1])
    return all(abs(p - q) <= slack for p, q in zip(a, b))


def _without_scraps(lines: list[LineRead]) -> list[LineRead]:
    """Next to a line that is certain, a few doubtful letters are a piece of the scene."""
    if not any(line.confidence > DOUBTFUL_CONFIDENCE for line in lines):
        return lines
    return [
        k
        for k in lines
        if k.confidence > DOUBTFUL_CONFIDENCE or (k.confidence > FAINT_CONFIDENCE and len(letters_of(k.text)) >= 5)
    ]


def place_of(line: LineRead) -> tuple[float, float, float]:
    """Middle x, middle y and height."""
    x1, y1, x2, y2 = line.box
    return (x1 + x2) / 2, (y1 + y2) / 2, float(y2 - y1)


def is_answer_beside(line: LineRead, other: LineRead) -> bool:
    """
    Whether one or two letters can be what the second speaker of a dialogue says: written like the beginning of
    a sentence, right above or below the other line, as high, with the same middle or left side.
    """
    first = next((c for c in line.text if c.isalpha()), "")
    if not (line.text.startswith("-") or first.isupper()):
        return False
    (x, y, height), (x_other, y_other, height_other) = place_of(line), place_of(other)
    return (
        0.6 <= height / max(1.0, height_other) <= 1.6
        and 0.5 * height_other <= abs(y - y_other) <= 1.6 * height_other
        and (abs(x - x_other) <= height_other or abs(line.box[0] - other.box[0]) <= 0.5 * height_other)
    )


def merge_lines(lines: list[LineRead]) -> list[LineRead]:
    """Keep the best reading where several cover the same place; top to bottom, left to right."""
    kept: list[LineRead] = []
    # Sure readings first, and among them the most complete one
    for line in sorted(
        lines,
        key=lambda r: (r.confidence >= 0.97, r.confidence >= 0.9, len(letters_of(r.text)), r.confidence),
        reverse=True,
    ):
        x1, y1, x2, y2 = line.box
        if not any(
            _shared(y1, y2, k.box[1], k.box[3]) > 0.5 and _shared(x1, x2, k.box[0], k.box[2]) > 0.3 for k in kept
        ):
            kept.append(line)
    if any(line.confidence > DOUBTFUL_CONFIDENCE for line in kept):
        kept = _without_scraps(kept)
        # One or two letters beside a real line are its last word, or a short answer on the line above or below it
        real = [k for k in kept if len(letters_of(k.text)) > 2]
        kept = [
            k
            for k in kept
            if not real
            or any(_shared(k.box[1], k.box[3], r.box[1], r.box[3]) > 0.5 for r in real)
            or (k.confidence > DOUBTFUL_CONFIDENCE and any(is_answer_beside(k, r) for r in real))
        ]
    return sorted(kept, key=lambda r: (r.box[1] + r.box[3], r.box[0]))


def rows_of(lines: list[LineRead]) -> list[LineRead]:
    """The rows of text from top to bottom; parts of one row are joined by a space."""
    rows: list[list[LineRead]] = []
    for line in lines:
        x1, y1, x2, y2 = line.box
        same_height = rows and _shared(y1, y2, rows[-1][-1].box[1], rows[-1][-1].box[3]) > 0.5
        if same_height and all(_shared(x1, x2, part.box[0], part.box[2]) < 0.5 for part in rows[-1]):
            rows[-1].append(line)
        else:
            rows.append([line])
    return [
        LineRead(
            " ".join(p.text for p in sorted(row, key=lambda p: p.box[0])),
            min(p.confidence for p in row),
            (min(p.box[0] for p in row), min(p.box[1] for p in row), max(p.box[2] for p in row), max(p.box[3] for p in row)),
        )
        for row in rows
    ]


def join_lines(lines: list[LineRead]) -> tuple[str, float]:
    """Text and confidence of a whole cue."""
    rows = rows_of(lines)
    return "\n".join(row.text for row in rows), min((row.confidence for row in rows), default=0.0)


def _without_cut_signs(lines: list[LineRead], width: int) -> list[LineRead]:
    """Leave out the end of a sign that hangs into the region from above, far beside a line in the middle."""

    def offset(line: LineRead) -> float:
        return abs((line.box[0] + line.box[2]) / 2 - width / 2)

    if not any(offset(line) <= 0.1 * width and line.confidence > DOUBTFUL_CONFIDENCE for line in lines):
        return lines
    return [line for line in lines if line.box[1] > 2 or offset(line) <= 0.2 * width]


def _inside(a: Box, b: Box) -> bool:
    slack = 0.1 * (b[3] - b[1])
    return a[0] >= b[0] - slack and a[1] >= b[1] - slack and a[2] <= b[2] + slack and a[3] <= b[3] + slack


def is_overlay(line: LineRead, box: Box, faint: bool, overlays: list[LineRead]) -> bool:
    """The row shows (a piece of) a watermark that stays on screen during the whole video."""
    letters = letters_of(line.text)
    for overlay in overlays:
        if _shared(box[1], box[3], overlay.box[1], overlay.box[3]) < 0.5:
            continue
        height = overlay.box[3] - overlay.box[1]
        if not faint:
            # A subtitle may use the same words on the same row: only the overlay itself has its exact extent
            same_place = max(abs(box[0] - overlay.box[0]), abs(box[2] - overlay.box[2])) <= height
            if same_place and agreement(line.text, overlay.text) >= 0.75:
                return True
        elif _shared(box[0], box[2], overlay.box[0], overlay.box[2]) >= 0.5:
            blocks = SequenceMatcher(None, letters, letters_of(overlay.text), autojunk=False).get_matching_blocks()
            if sum(b.size for b in blocks if b.size >= 2) >= 0.4 * len(letters):
                return True
    return False


def _goes_on_beside(box: Box, value: np.ndarray) -> bool:
    """Whether there is something as bright as the letters right beside this box."""
    x1, y1, x2, y2 = box
    reach = round(1.2 * (y2 - y1))
    bright = value[y1:y2] >= max(1.0, 0.8 * float(np.percentile(value[y1:y2, x1:x2], 99)))
    sides = (bright[:, max(0, x1 - reach) : x1], bright[:, x2 : x2 + reach])
    return any(side.size > 0 and side.mean() > 0.03 for side in sides)


def is_ghost(raw: np.ndarray, darkest: np.ndarray, box: Box) -> bool:
    """
    Whether the text in `darkest` is not really there in `raw`, a single frame of the same span.

    A letter stands out from what is around it in both. Marks that the darkest pixels of many frames
    happen to form, or that come from one frame of the subtitle before or after, do so only in `darkest`.
    """
    x1, y1, x2, y2 = box
    bright = cv2.cvtColor(clean_line(darkest, box), cv2.COLOR_BGR2GRAY)
    letters = cv2.compare(bright, max(1.0, 0.7 * float(np.percentile(bright, 99.5))), cv2.CMP_GE)
    near, far = (cv2.dilate(letters, np.ones((n, n), np.uint8)) for n in (3, 7))
    inside, around = letters > 0, cv2.subtract(far, near) > 0
    if np.count_nonzero(inside) < 30 or not around.any():
        return False

    def contrast(picture: np.ndarray) -> float:
        luma = cv2.cvtColor(picture[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        return float(np.median(luma[inside])) - float(np.median(luma[around]))

    seen = contrast(darkest)  # negative for dark letters
    return seen != 0 and contrast(raw) / seen < 0.6


class StableCueReader:
    """Finds and reads the Vietnamese lines of one cue. `read` may be called from several threads."""

    def __init__(self, provider_code: str) -> None:
        self._detector = RapidOCR(
            params={
                **_QUIET,
                "Global.use_rec": False,
                "Det.limit_side_len": DETECT_MAX_SIDE,
                "Det.limit_type": "max",
                "EngineConfig.onnxruntime.use_dml": provider_code == "dml",
                "EngineConfig.onnxruntime.use_cuda": provider_code == "cuda",
            }
        )
        self._detector_lock = threading.Lock()  # DirectML sessions must not run twice at the same time
        self._local = threading.local()
        self._vietnamese = VietnameseLineRecognizer(threads=1)
        self._speller = Speller(self._vietnamese.chars)
        self._overlays: list[LineRead] = []

    def learn_overlays(self, image: np.ndarray | None) -> None:
        """Remember the text of static_overlay.StaticOverlay.picture, so that later cues leave it out."""
        self._overlays = []
        if image is None:
            return
        for box in self._find_rows(image, 0, image.shape):
            cross = self._cross_read(image[box[1] : box[3], box[0] : box[2]])
            if cross.confidence >= 0.7 and len(letters_of(cross.text)) >= 4:
                self._overlays.append(LineRead(cross.text, cross.confidence, box))

    def read(
        self,
        raw: np.ndarray,
        darkest: np.ndarray,
        min_confidence: float,
        above: tuple[np.ndarray, np.ndarray] | None = None,
        letters: np.ndarray | None = None,
        letters_above: np.ndarray | None = None,
    ) -> list[LineRead]:
        """
        The Vietnamese lines of a cue, top to bottom; none means that it is no subtitle. After them come the
        lines in Chinese, Japanese or Korean, marked as `foreign`.

        `above`: (raw, darkest) of what is right above the region; a line there has a negative y.
        `letters`: where strokes of letters were seen (any scale); no such place stays unread.
        `letters_above`: the same (and same scale) for lines of this cue above the region.
        """
        foreign = self._local.foreign = []  # filled by _read_row
        rows = [] if letters is None else rows_of_letters(letters, raw.shape)
        known = self._read_rows(rows, raw, darkest, min_confidence)
        lines = known or self._read_region(raw, darkest, min_confidence)
        if letters is not None and not known:
            lines = self._read_overlooked(lines, letters, raw, darkest, min_confidence)
        seen_above = letters_above is not None and letters_above.any()
        if known and rows[0][1] > 1.5 * (rows[0][3] - rows[0][1]) and not seen_above:
            above = None  # one more line would still fit into the region
        if above is not None:
            strokes = None
            if letters_above is not None and (seen_above or letters[:2].any()):  # the edge cuts or touches a line
                strokes = np.vstack([letters_above, letters])
            lines = self._read_above(lines, raw, darkest, above, min_confidence, strokes)
        lines = _without_cut_signs(lines, raw.shape[1])
        return lines + original_lines(foreign, lines)

    def _read_rows(
        self, rows: list[Box], raw: np.ndarray, darkest: np.ndarray, min_confidence: float
    ) -> list[LineRead] | None:
        """The lines of these rows when all of them read without a doubt: then the slow search for text is spared."""
        lines = []
        value = darkest.max(axis=2)
        for box in rows:
            line, certain = self._read_row(box, raw, darkest, min_confidence)
            if not certain:
                return None
            if line is None:
                continue  # Chinese, or part of a watermark
            if _goes_on_beside(box, value) or unknown_words(line.text):
                return None
            lines.append(line)
        return lines

    def _read_region(self, raw: np.ndarray, darkest: np.ndarray, min_confidence: float) -> list[LineRead]:
        lines = self._read_bright_text(raw, darkest, min_confidence)
        if not any(line.confidence > DOUBTFUL_CONFIDENCE for line in lines):
            negative = cv2.bitwise_not(raw)  # dark letters on a light box
            lines = merge_lines(lines + self._read_images([(negative, 0)], negative, negative, min_confidence))
        return lines

    def _read_overlooked(
        self, lines: list[LineRead], letters: np.ndarray, raw: np.ndarray, darkest: np.ndarray, min_confidence: float
    ) -> list[LineRead]:
        """Read the rows of `letters` that no line covers from end to end: short words escape the text detector."""
        for box in rows_of_letters(letters, raw.shape):
            covered = [k for k in lines if _shared(k.box[1], k.box[3], box[1], box[3]) > 0.5]
            width = sum(max(0, min(k.box[2], box[2]) - max(k.box[0], box[0])) for k in covered)
            if width >= 0.85 * (box[2] - box[0]):
                continue
            line, _ = self._read_row(box, raw, darkest, min_confidence)
            if line is not None and len(letters_of(line.text)) > sum(len(letters_of(k.text)) for k in covered):
                lines = sorted([k for k in lines if k not in covered] + [line], key=lambda k: (k.box[1], k.box[0]))
        return _without_scraps(lines)

    def _read_above(
        self,
        lines: list[LineRead],
        raw: np.ndarray,
        darkest: np.ndarray,
        above: tuple[np.ndarray, np.ndarray],
        min_confidence: float,
        strokes: np.ndarray | None,
    ) -> list[LineRead]:
        """
        Add the lines of the same subtitle that lie above the region or are cut by its edge.

        A subtitle of two or three lines grows upwards, out of a region that fits one line. What stands above
        belongs to it when it follows closely, has the same height and the same middle or left side.
        `strokes`: of all its letters, for the picture above and that of the region together.
        """
        if strokes is None and np.count_nonzero(above[1].max(axis=2) >= FAINT) < 100:
            return lines
        edge, width = above[0].shape[0], raw.shape[1]
        whole_raw, whole = np.vstack([above[0], raw]), np.vstack([above[1], darkest])
        rows = self._find_rows(keep_bright(remove_border_background(whole)), 0, whole.shape)
        if strokes is not None:
            rows = _with_overlooked(rows, [r for r in rows_of_letters(strokes, whole.shape) if r[1] < edge])
        central = [r for r in rows if abs(r[0] + r[2] - width) <= 0.2 * width]
        inside = [r for r in central if r[1] + r[3] >= 2 * edge]
        cut = [r for r in central if r[1] + r[3] < 2 * edge and r[3] > edge]
        chain = inside[:1] or cut[-1:]
        if not chain:
            return lines
        for row in sorted(central, key=lambda r: r[3], reverse=True):
            low, height = chain[-1], row[3] - row[1]
            if row[1] + row[3] >= low[1] + low[3]:
                continue
            aligned = abs(row[0] + row[2] - low[0] - low[2]) <= 2 * height or abs(row[0] - low[0]) <= 0.5 * height
            if low[1] - row[3] > 0.5 * height or not 0.6 <= height / (low[3] - low[1]) <= 1.6 or not aligned:
                break
            chain.append(row)
        for row in chain:
            if row[1] >= edge:
                continue  # lies in the region and has been read there
            line, _ = self._read_row(row, whole_raw, whole, min_confidence)
            if line is None:
                continue
            x1, y1, x2, y2 = row
            box = (x1, y1 - edge, x2, y2 - edge)
            same = [k for k in lines if abs(k.box[1] + k.box[3] - y1 - y2 + 2 * edge) <= 0.8 * (y2 - y1)]
            lines = [k for k in lines if k not in same] + [LineRead(line.text, line.confidence, box)]
        return sorted(lines, key=lambda k: (k.box[1] + k.box[3], k.box[0]))

    def _read_bright_text(self, raw: np.ndarray, darkest: np.ndarray, min_confidence: float) -> list[LineRead]:
        # The detector can miss the first word in one image and find it in the other
        cleaned = remove_border_background(darkest)
        lines = self._read_images(
            [(keep_bright(cleaned), 0), (cleaned, 0), (darkest, 0)], raw, darkest, min_confidence
        )
        left, right = int(0.2 * raw.shape[1]), int(0.8 * raw.shape[1])
        # A line that is not in every frame of the span is only whole in the single frame
        for search, picture in (((darkest[:, left:right], left), darkest), ((raw, 0), raw)):
            if any(line.confidence > DOUBTFUL_CONFIDENCE for line in lines):
                break
            lines = merge_lines(lines + self._read_images([search], raw, picture, min_confidence))
        return lines

    def _read_images(
        self, images: list[tuple[np.ndarray, int]], raw: np.ndarray, darkest: np.ndarray, min_confidence: float
    ) -> list[LineRead]:
        """Read every row found in any of the images (each with its x offset); the rest is not read twice."""
        lines: list[LineRead] = []
        seen: list[Box] = []
        settled: list[Box] = []  # rows whose content is certain
        for image, offset in images:
            for box in self._find_rows(image, offset, raw.shape):
                if any(_nearly_equal(box, b) for b in seen) or any(_inside(box, b) for b in settled):
                    continue
                seen.append(box)
                line, certain = self._read_row(box, raw, darkest, min_confidence)
                if certain:
                    settled.append(box)
                if line is not None:
                    lines.append(line)
                    tighter = None if certain else self._tighter_box(box, darkest)
                    if tighter is not None:
                        seen.append(tighter)
                        again, certain = self._read_row(tighter, raw, darkest, min_confidence)
                        if certain:
                            settled.append(box)
                        if again is not None:
                            lines.append(again)
        return merge_lines(lines)

    def _tighter_box(self, box: Box, darkest: np.ndarray) -> Box | None:
        """
        The text row inside a box that is much taller, or None.

        A scene that touches the letters can blow up their box. The recognizer scales a line to a fixed
        height, so in such a box small accents vanish ("Hắn" becomes "Hán").
        """
        x1, y1, x2, y2 = box
        strip = darkest[y1:y2, x1:x2]
        rows = self._find_rows(strip, 0, strip.shape)
        if len(rows) != 1 or rows[0][3] - rows[0][1] > 0.75 * (y2 - y1):
            return None
        left, top, right, bottom = rows[0]
        return x1 + left, y1 + top, x1 + right, y1 + bottom

    def _read_row(
        self, box: Box, raw: np.ndarray, darkest: np.ndarray, min_confidence: float
    ) -> tuple[LineRead | None, bool]:
        """The Vietnamese line in this box, if any, and whether its content is certain."""
        x1, y1, x2, y2 = whole = with_end_dots(darkest, box)
        strip = darkest[y1:y2, x1:x2]
        clean = clean_line(darkest, whole)
        value = clean.max(axis=2)  # brightness of the strongest colour: red and blue text count as bright
        faint = float(np.percentile(value, 99)) < FAINT
        cross = self._cross_read(clean)
        if not cross.text:
            cross = self._cross_read(strip)  # letters without an outline were painted over
        if is_foreign_line(cross):
            getattr(self._local, "foreign", []).append(LineRead(cross.text, cross.confidence, box, foreign=True))
            return None, True
        if is_overlay(cross, box, faint, self._overlays):
            return None, True

        variations = _variations(trim_sides(clean))
        readings = [self._vietnamese_read(image) for image in variations[:2]]
        if cross.confidence < CLUELESS and all(
            r.confidence < CLUELESS and agreement(r.text, cross.text) < 0.5 for r in readings
        ):
            return None, False  # a piece of the scene: everyone sees something else in it
        readings += [self._vietnamese_read(image) for image in variations[2:]]
        if max(agreement(r.text, cross.text) for r in readings) < 0.8:
            others = (strip, raw[y1:y2, x1:x2], cv2.cvtColor(value, cv2.COLOR_GRAY2BGR))
            readings += [self._vietnamese_read(image) for image in others]
        line = decide_line(readings, cross, min_confidence, faint, partial(self._respell, clean, cross.text))
        if line is None:
            return None, False
        if line.confidence <= DOUBTFUL_CONFIDENCE and is_overlay(line, box, True, self._overlays):
            return None, True  # the other recognizer could not read this piece of the watermark
        certain = line.confidence >= 0.97
        if not certain and is_ghost(raw, darkest, box):
            return None, False
        return LineRead(line.text, line.confidence, box), certain

    def _vietnamese_read(self, image: np.ndarray) -> LineRead:
        log_probs = self._vietnamese.log_probs(image)
        return LineRead(*self._vietnamese.decode(log_probs), log_probs=log_probs)

    def _respell(self, clean: np.ndarray, other: str, text: str, readings: list[LineRead]) -> str:
        runs = [(r.text, r.log_probs) for r in readings if r.log_probs is not None]
        return self._speller.respell(text, runs, clean, other)

    def _cross_read(self, strip: np.ndarray) -> LineRead:
        recognizer = getattr(self._local, "recognizer", None)
        if recognizer is None:
            # Line widths change all the time, which DirectML answers with a shader rebuild: stay on the CPU
            threads = {"EngineConfig.onnxruntime.intra_op_num_threads": 1}
            recognizer = self._local.recognizer = RapidOCR(params={**_QUIET, **threads, "Global.use_det": False})
        found = recognizer(strip, use_det=False, use_cls=False, use_rec=True)
        return LineRead(found.txts[0], float(found.scores[0])) if found.txts else LineRead("", 0.0)

    def _find_rows(self, image: np.ndarray, offset: int, shape: tuple[int, ...]) -> list[Box]:
        """Text rows from top to bottom in the coordinates of the full crop; boxes of one row are joined."""
        height, width = shape[:2]
        with self._detector_lock:
            out = self._detector(image, use_det=True, use_cls=False, use_rec=False, unclip_ratio=1.6)
        rows: list[list[float]] = []
        boxes = [] if out.boxes is None else [np.asarray(b, dtype=np.float32) for b in out.boxes]
        for box in sorted(boxes, key=lambda b: float(b[:, 0].min())):
            x1, y1 = box.min(axis=0)
            x2, y2 = box.max(axis=0)
            h = y2 - y1
            if h < 10 or x2 - x1 < 8:
                continue
            x1, x2 = x1 + offset, x2 + offset
            for row in rows:
                rh = row[3] - row[1]
                same_line = abs((y1 + y2) - (row[1] + row[3])) <= 1.0 * min(h, rh)  # centres at most half a line apart
                if same_line and min(h, rh) >= 0.5 * max(h, rh) and x1 - row[2] <= 1.2 * min(h, rh):
                    row[:] = [min(row[0], x1), min(row[1], y1), max(row[2], x2), max(row[3], y2)]
                    break
            else:
                rows.append([x1, y1, x2, y2])
        rows.sort(key=lambda r: r[1])
        result = []
        for x1, y1, x2, y2 in rows:
            h = y2 - y1
            result.append(
                (
                    max(0, int(x1 - 0.12 * h)),
                    max(0, int(y1 - 0.08 * h)),
                    min(width, int(x2 + 0.12 * h) + 1),
                    min(height, int(y2 + 0.04 * h) + 1),
                )
            )
        return result

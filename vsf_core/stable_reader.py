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

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import unicodedata

import cv2
import numpy as np
from rapidocr import RapidOCR

from vsf_core.cleaner import _VI_SYLLABLE_RE
from vsf_core.vi_recognizer import VietnameseLineRecognizer

DETECT_MAX_SIDE = 1280
AGREE = 0.6  # share of equal letters from which two readings are the same line
# Subtitles are drawn at (nearly) full brightness in some colour, translucent watermarks are not
FAINT = 170
DOUBTFUL_CONFIDENCE = 0.5  # shown as "needs review" in the table
_END_MARKS = re.compile(r"[\s.,:;!?…]*$")
FAINT_CONFIDENCE = 0.46  # readable, but dim like a watermark
Box = tuple[int, int, int, int]  # x1, y1, x2, y2
_STRAY_MARKS = "/\\|\"[]{}<>_*=~^`"


@dataclass(slots=True)
class LineRead:
    text: str
    confidence: float
    box: Box = (0, 0, 0, 0)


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
    value = bgr.max(axis=2)
    if np.percentile(value, 99.5) < 200:  # nothing here is as bright as a normal subtitle
        return bgr
    ramp = np.clip((np.arange(256, dtype=np.float32) - 120.0) / 60.0, 0.0, 1.0)
    return np.rint(bgr * ramp[value][:, :, None]).astype(np.uint8)


def _variations(line: np.ndarray) -> list[np.ndarray]:
    """The same line in slightly different positions and widths: a wrong accent rarely survives all of them."""
    height, width = line.shape[:2]
    pad = max(1, height // 12)

    def framed(top: int, bottom: int) -> np.ndarray:
        return cv2.copyMakeBorder(line, top, bottom, 0, 0, cv2.BORDER_CONSTANT)

    narrow = cv2.resize(line, (max(8, int(0.94 * width)), height), interpolation=cv2.INTER_AREA)
    return [line, framed(pad, 0), framed(0, pad), framed(pad, pad), narrow]


def _is_cjk(ch: str) -> bool:
    return "\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af"


def _letters(text: str) -> str:
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in plain if c.isalnum())


def agreement(a: str, b: str) -> float:
    """0..1: how far two readings consist of the same letters, accents aside."""
    a, b = _letters(a), _letters(b)
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def is_foreign_line(cross: LineRead) -> bool:
    """The multilingual recognizer is sure that this line is Chinese, Japanese or Korean."""
    cjk = sum(map(_is_cjk, cross.text))
    if cjk == 0 or cross.confidence < 0.6:
        return False
    # A faint watermark behind the line may add Latin letters, never whole CJK words
    return cjk >= 2 or cjk >= 0.5 * len(_letters(cross.text))


def reconcile(text: str, cross: str) -> str:
    """Correct what AsterNet is known to get wrong, using the second reading of the same line."""
    for mark in _STRAY_MARKS:
        if mark not in cross:
            text = text.replace(mark, "")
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
    best = max(readings, key=lambda r: (round(agreement(r.text, cross), 1), r.confidence))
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
    readings: list[LineRead], cross: LineRead, min_confidence: float, faint: bool = False
) -> LineRead | None:
    """One line from several AsterNet readings and the multilingual one; None when it is no Vietnamese text."""
    if is_foreign_line(cross):
        return None
    readings = [r for r in readings if r.text.strip()] or [LineRead("", 0.0)]
    best = vote(readings, cross.text)
    if agreement(best.text, cross.text) >= AGREE:
        text = reconcile(best.text, cross.text)
        confidence = FAINT_CONFIDENCE if faint else max(best.confidence, cross.confidence)
        # One or two letters are easily seen in a picture ("Ừ" is a real line too): let the user judge
        if len(_letters(text)) <= 2 and min(best.confidence, cross.confidence) < 0.8:
            plausible = _VI_SYLLABLE_RE.match(_letters(text)) is not None
            return LineRead(text, DOUBTFUL_CONFIDENCE) if plausible and not faint else None
        return LineRead(text, confidence) if _letters(text) else None
    if faint or any(map(_is_cjk, cross.text)):
        return None
    # Only one of them can read it: keep a sentence the user can still judge, drop random marks
    sure = max(readings, key=lambda r: r.confidence)
    if sure.confidence >= max(0.9, min_confidence) and len(_letters(sure.text)) >= 3:
        return LineRead(sure.text, DOUBTFUL_CONFIDENCE)
    if cross.confidence >= max(0.85, min_confidence) and len(_letters(cross.text)) >= 5:
        return LineRead(cross.text, DOUBTFUL_CONFIDENCE)
    return None


def _shared(a1: int, a2: int, b1: int, b2: int) -> float:
    """Share of the shorter of two spans that lies inside the other one."""
    return max(0, min(a2, b2) - max(a1, b1)) / max(1, min(a2 - a1, b2 - b1))


def _nearly_equal(a: Box, b: Box) -> bool:
    slack = 0.15 * (b[3] - b[1])
    return all(abs(p - q) <= slack for p, q in zip(a, b))


def merge_lines(lines: list[LineRead]) -> list[LineRead]:
    """Keep the best reading where several cover the same place; top to bottom, left to right."""
    kept: list[LineRead] = []
    # Sure readings first, and among them the most complete one
    for line in sorted(
        lines,
        key=lambda r: (r.confidence >= 0.97, r.confidence >= 0.9, len(_letters(r.text)), r.confidence),
        reverse=True,
    ):
        x1, y1, x2, y2 = line.box
        if not any(
            _shared(y1, y2, k.box[1], k.box[3]) > 0.5 and _shared(x1, x2, k.box[0], k.box[2]) > 0.3 for k in kept
        ):
            kept.append(line)
    if any(line.confidence > DOUBTFUL_CONFIDENCE for line in kept):
        kept = [
            k
            for k in kept
            if k.confidence > DOUBTFUL_CONFIDENCE
            or (k.confidence > FAINT_CONFIDENCE and len(_letters(k.text)) >= 5)
        ]
        # Nobody puts one or two letters on a row of their own next to a real line
        real = [k for k in kept if len(_letters(k.text)) > 2]
        kept = [
            k for k in kept if not real or any(_shared(k.box[1], k.box[3], r.box[1], r.box[3]) > 0.5 for r in real)
        ]
    return sorted(kept, key=lambda r: (r.box[1] + r.box[3], r.box[0]))


def join_lines(lines: list[LineRead]) -> tuple[str, float]:
    """Text and confidence of a whole cue; parts of one row are joined by a space."""
    if not lines:
        return "", 0.0
    rows: list[list[LineRead]] = []
    for line in lines:
        if rows and _shared(line.box[1], line.box[3], rows[-1][-1].box[1], rows[-1][-1].box[3]) > 0.5:
            rows[-1].append(line)
        else:
            rows.append([line])
    text = "\n".join(" ".join(p.text for p in sorted(row, key=lambda p: p.box[0])) for row in rows)
    return text, min(line.confidence for line in lines)


class StableCueReader:
    """Finds and reads the Vietnamese lines of one cue."""

    def __init__(self, provider_code: str, recognizer: VietnameseLineRecognizer) -> None:
        common = {"Global.log_level": "error", "Global.use_cls": False}
        self._detector = RapidOCR(
            params={
                **common,
                "Global.use_rec": False,
                "Det.limit_side_len": DETECT_MAX_SIDE,
                "Det.limit_type": "max",
                "EngineConfig.onnxruntime.use_dml": provider_code == "dml",
                "EngineConfig.onnxruntime.use_cuda": provider_code == "cuda",
            }
        )
        # Line widths change all the time, which DirectML answers with a shader rebuild: stay on the CPU
        self._cross = RapidOCR(params={**common, "Global.use_det": False})
        self._vietnamese = recognizer

    def read(self, raw: np.ndarray, darkest: np.ndarray, min_confidence: float) -> tuple[str, float]:
        """Text and confidence of a cue; an empty text means that no Vietnamese line was found."""
        lines = self._read_bright_text(raw, darkest, min_confidence)
        if not lines:
            negative = cv2.bitwise_not(raw)  # dark letters on a light box
            lines = self._read_rows(self._find_rows(negative, 0, raw.shape), negative, negative, min_confidence)
        return join_lines(lines)

    def _read_bright_text(self, raw: np.ndarray, darkest: np.ndarray, min_confidence: float) -> list[LineRead]:
        width = raw.shape[1]
        left, right = int(0.2 * width), int(0.8 * width)
        # The detector can miss the first word in one image and find it in the other
        cleaned = remove_border_background(darkest)
        rows: list[Box] = []
        for image in (keep_bright(cleaned), cleaned, darkest):
            rows += [r for r in self._find_rows(image, 0, raw.shape) if not any(_nearly_equal(r, q) for q in rows)]
        lines = merge_lines(self._read_rows(rows, raw, darkest, min_confidence))
        for search, offset in ((darkest[:, left:right], left), (raw, 0)):
            if any(line.confidence > DOUBTFUL_CONFIDENCE for line in lines):
                break
            more = self._read_rows(self._find_rows(search, offset, raw.shape), raw, darkest, min_confidence)
            lines = merge_lines(lines + more)
        return lines

    def _cross_read(self, strip: np.ndarray) -> LineRead:
        found = self._cross(strip, use_det=False, use_cls=False, use_rec=True)
        return LineRead(found.txts[0], float(found.scores[0])) if found.txts else LineRead("", 0.0)

    def _read_rows(
        self, rows: list[Box], raw: np.ndarray, darkest: np.ndarray, min_confidence: float
    ) -> list[LineRead]:
        lines: list[LineRead] = []
        for x1, y1, x2, y2 in rows:
            strip = darkest[y1:y2, x1:x2]
            clean = keep_bright(remove_border_background(strip))
            cross = self._cross_read(clean)
            if not cross.text:
                cross = self._cross_read(strip)  # letters without an outline were painted over
            if is_foreign_line(cross):
                continue
            value = clean.max(axis=2)  # brightness of the strongest colour: red and blue text count as bright
            readings = [LineRead(*self._vietnamese.recognize_line(image)) for image in _variations(clean)]
            if max(agreement(r.text, cross.text) for r in readings) < 0.8:
                others = (strip, raw[y1:y2, x1:x2], cv2.cvtColor(value, cv2.COLOR_GRAY2BGR))
                readings += [LineRead(*self._vietnamese.recognize_line(image)) for image in others]
            line = decide_line(readings, cross, min_confidence, faint=float(np.percentile(value, 99)) < FAINT)
            if line is not None:
                lines.append(LineRead(line.text, line.confidence, (x1, y1, x2, y2)))
        return lines

    def _find_rows(self, image: np.ndarray, offset: int, shape: tuple[int, ...]) -> list[Box]:
        """Text rows from top to bottom in the coordinates of the full crop; boxes of one row are joined."""
        height, width = shape[:2]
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

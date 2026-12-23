"""
Second look for subtitles, by what their letters are: bright strokes shut in by a dark outline.

The rules of original_detector.py compare all strokes of a picture and lose a short word on a scene
that is full of strokes itself (a carpet, armour, a fence). Here single letters are followed: patches that stay
bright for some frames, every pixel of which has something dark close by, standing in a row near the middle.
A scene hardly ever does that, so little else turns up. Subtitles without a dark outline are left to
the other rules.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

BLOCK = 5  # frames looked at together, every STEP frames; a subtitle of BLOCK + STEP - 1 frames cannot slip through
STEP = 4
SHORTEST = 7  # frames
FILL = 150  # at least the strongest colour channel inside a letter: red or blue ones are bright too
OUTLINE = 85  # at most the luminance around it: a navy blue outline is dark too
LIT = 130  # a pixel of a letter that is on screen
SHOWN = 0.6  # share of a row's pixels that are lit, and of its outline that is not, while it is on screen
KEPT = 0.8  # share of the pixels lit at first that have to stay lit
OTHER = 0.1  # share of a row's pixels that were dark a moment ago, or are now, once it shows other letters
FEW = 0.3  # letters with this share of the pixels of the next ones were no text, only a glint of the scene
CENTRE_OFFSET = 0.25  # of the region width
SETTLED = BLOCK + 2 * STEP  # a subtitle found later cannot begin more than this many frames before the next block
LONGEST_MS = 15_000  # what stands longer is a sign or a logo, no line that somebody says


@dataclass(slots=True)
class TrackedText:
    """One subtitle; its pictures have the size of the crops, `letters` marks its strokes in the region."""

    first: int  # frames first .. end-1, counted from the first one that was added
    end: int
    start_ms: int
    end_ms: int
    letters: np.ndarray
    raw: np.ndarray
    darkest: np.ndarray
    # Its letters were seen without a break until then: a wild scene can end it with the letters still there
    seen_until_ms: int = 0


@dataclass(slots=True)
class _Frame:
    pos_ms: int
    value: np.ndarray  # strongest colour channel
    luma: np.ndarray
    crop: np.ndarray


class _Row:
    """The pixels that tell whether a frame shows a row of letters."""

    def __init__(self, letters: np.ndarray, frame: _Frame) -> None:
        """`frame` shows them."""
        self.inside = np.flatnonzero(letters)
        # A red scene is as bright, but less light
        luma = frame.luma.ravel()[self.inside]
        self._least = 0.6 * float(np.median(luma))
        self._light = self.inside[luma >= self._least]  # without pieces of a red scene
        self._dark = min(OUTLINE, 0.8 * self._least)
        # A light scene and the letters of the next line can light up most of their places, but fewer than they did
        self._enough = max(SHOWN * len(self.inside), KEPT * self._lit_points(frame))
        near, far = (cv2.dilate(letters, np.ones((n, n), np.uint8)) for n in (3, 5))
        self.outline = np.flatnonzero(cv2.subtract(far, near))

    def _lit_points(self, frame: _Frame) -> int:
        value, luma = frame.value.ravel()[self.inside], frame.luma.ravel()[self.inside]
        return np.count_nonzero((value >= LIT) & (luma >= self._least))

    def other_in(self, frame: _Frame) -> bool:
        """The outline of other letters is on it: the scene can hide letters, but not darken them."""
        return np.count_nonzero(frame.luma.ravel()[self._light] < self._dark) >= OTHER * len(self._light)

    def lit_in(self, frame: _Frame) -> bool:
        """Bright letters on their dark outline; a bright scene lights up both."""
        outline = frame.luma.ravel()[self.outline]
        return (
            self._lit_points(frame) >= self._enough
            and not self.other_in(frame)
            and np.count_nonzero(outline < LIT) >= SHOWN * len(self.outline)
        )

    def stands_out_in(self, frame: _Frame) -> bool:
        """Less strict: the letters are lit, and what is around them is clearly darker."""
        luma = frame.luma.ravel()
        inside = float(np.median(luma[self.inside]))
        lit = np.median(frame.value.ravel()[self.inside]) >= LIT and inside >= self._least
        return bool(lit and inside - np.median(luma[self.outline]) >= 50)


def _split(labels: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """The number of every row in `labels` and its letters."""
    return [(k, cv2.compare(labels, k, cv2.CMP_EQ)) for k in np.unique(labels[labels > 0]).tolist()]


def _rows_of(labels: np.ndarray, frame: _Frame) -> list[_Row]:
    return [_Row(letters, frame) for _, letters in _split(labels)]


@dataclass(slots=True)
class _Open:
    first: int
    start_ms: int
    labels: np.ndarray
    rows: list[_Row]
    raw: np.ndarray
    darkest: np.ndarray

    def shown_in(self, frame: _Frame) -> bool:
        return all(row.lit_in(frame) for row in self.rows)

    def change(self, labels: np.ndarray, frame: _Frame) -> None:
        self.labels, self.rows = labels, _rows_of(labels, frame)


class LetterTracker:
    """Give it every frame in order; finished subtitles come back from `take`."""

    def __init__(self, frame_h: int, scale: float, above: int = 0, any_place: bool = False) -> None:
        self._height, self._scale, self._above, self._any_place = frame_h, scale, above, any_place
        self._frames: deque[_Frame] = deque()
        self._first = 0  # number of the oldest frame held
        self._next = 0  # block to look at next
        self._now: _Open | None = None
        self._ignored: _Row | None = None  # letters that stand there for too long
        self._ignored_zone: np.ndarray | None = None
        self._changed_at = 0  # where the last subtitle was closed
        self._closed_no_line = False  # its letters were nowhere in the middle: a glint of the scene
        self._free_from = 0  # frames before belong to a reported subtitle
        self._found: list[TrackedText] = []
        self._last: tuple[TrackedText, list[_Row]] | None = None  # the last one, while its letters may still stand

    def add(self, pos_ms: int, crop: np.ndarray) -> None:
        region = crop[self._above :]
        if self._scale != 1.0:
            # Four times as fast as INTER_AREA, and as good while no pixel is skipped
            how = cv2.INTER_LINEAR if self._scale >= 0.5 else cv2.INTER_AREA
            region = cv2.resize(region, None, fx=self._scale, fy=self._scale, interpolation=how)
        blue, green, red = cv2.split(region)
        value = cv2.max(cv2.max(blue, green), red)
        self._frames.append(_Frame(pos_ms, value, cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), crop))
        if self._first + len(self._frames) >= self._next + STEP + BLOCK:
            self._advance()

    def finish(self, end_ms: int) -> None:
        """No more frames; `end_ms` is when the last one leaves the screen."""
        last = self._first + len(self._frames)
        while self._next + BLOCK <= last:
            self._advance()
        if self._now is not None:
            self._close(last, end_ms)
        for number, frame in enumerate(self._frames, self._first):
            self._see_last_in(number, frame)
        self._frames.clear()
        self._next = last + SETTLED

    def take(self) -> list[TrackedText]:
        found, self._found = self._found, []
        return found

    @property
    def open_since(self) -> int | None:
        """First frame of the subtitle on screen, once it is sure to be reported."""
        now = self._now
        return now.first if now is not None and self._next - now.first > SHORTEST + STEP else None

    @property
    def decided(self) -> int:
        """Frames before this one belong for good to a reported subtitle, to the one on screen, or to none."""
        return self._next - SETTLED

    @property
    def settled(self) -> int:
        """The same without those of the subtitle on screen."""
        return self.decided if self._now is None else min(self.decided, self._now.first)

    # ------------------------------------------------------------------ one block

    def _advance(self) -> None:
        number, self._next = self._next, self._next + STEP
        labels = self._letters_at(number)
        if self._now is not None:
            self._follow(number, labels)
            if self._now is None and self._ignored is not None:
                labels = self._letters_at(number)  # without those that stand there for too long
        if self._now is None:
            if number < self._changed_at:  # the block shows two subtitles: look at the frames of the second one
                number = self._changed_at
                labels = self._letters_at(number) if len(self._held(number, number + BLOCK)) == BLOCK else None
            if labels is not None:
                self._begin(number, labels)
        keep_from = self._next - SETTLED
        while self._first < keep_from:
            self._see_last_in(self._first, self._frames[0])
            self._frames.popleft()
            self._first += 1

    def _see_last_in(self, number: int, frame: _Frame) -> None:
        if self._last is not None and number >= self._last[0].end:
            text, rows = self._last
            if all(row.stands_out_in(frame) for row in rows):
                text.seen_until_ms = frame.pos_ms
            else:
                self._last = None

    def _letters_at(self, number: int) -> np.ndarray | None:
        frames = self._held(number, number + BLOCK)
        darkest, brightest = frames[0].value, frames[0].luma
        for frame in frames[1:]:
            darkest, brightest = cv2.min(darkest, frame.value), cv2.max(brightest, frame.luma)
        if self._ignored is not None:
            if self._ignored.lit_in(self._held(number, number + 1)[0]):
                darkest = cv2.bitwise_and(darkest, self._ignored_zone)
            else:
                self._ignored = self._ignored_zone = None
        return find_letters(darkest, brightest, self._height, self._any_place)

    def _held(self, begin: int, end: int) -> list[_Frame]:
        size = len(self._frames)
        return [self._frames[i] for i in range(max(0, begin - self._first), min(size, end - self._first))]

    def _begin(self, number: int, labels: np.ndarray) -> None:
        frames = self._held(number, number + BLOCK)
        middle = frames[BLOCK // 2]
        rows = _rows_of(labels, middle)
        now = _Open(number, frames[0].pos_ms, labels, rows, middle.crop, frames[0].crop.copy())
        glint = self._found[-1] if self._found and self._found[-1].end == number else None
        if glint is not None:
            before, count = cv2.countNonZero(glint.letters), cv2.countNonZero(labels)
            a_line = self._closed_no_line and self._has_line(labels) and count >= FEW * before
            if before >= FEW * count and not a_line:
                glint = None  # this was a subtitle, and its frames are its own
        free_from = self._free_from if glint is None else glint.first
        main = self._main_rows(now)
        for frame in reversed(self._held(max(free_from, number - BLOCK - STEP), number)):
            if not all(row.lit_in(frame) for row in main):
                break
            now.first, now.start_ms = now.first - 1, frame.pos_ms
        for frame in frames[1:STEP]:
            cv2.min(now.darkest, frame.crop, now.darkest)
        if glint is not None and now.first < glint.end:
            self._cut_off(glint, now)
        self._now = now

    def _cut_off(self, glint: TrackedText, now: _Open) -> None:
        """A piece of the scene passed for letters until after the subtitle `now` had begun: that one goes first."""
        self._free_from = now.first
        glint.end, glint.end_ms = now.first, now.start_ms
        glint.seen_until_ms = min(glint.seen_until_ms, now.start_ms)
        self._last = None
        if glint.end <= glint.first:
            self._found.pop()

    def _follow(self, number: int, labels: np.ndarray | None) -> None:
        now, frames = self._now, self._held(number, number + STEP)
        # What the whole block shows comes first: it may be a line that joined a glint which leaves in this block
        if labels is not None and now.shown_in(frames[0]) and not self._go_on_beside(number, labels):
            return
        for i, frame in enumerate(frames):
            if not now.shown_in(frame):
                if not self._go_on_with_rest(number + i):
                    return
                break
        for frame in frames:
            if now.shown_in(frame):
                cv2.min(now.darkest, frame.crop, now.darkest)
        start = self._held(number, number + 1)[0].pos_ms
        if start - now.start_ms > LONGEST_MS:
            letters = cv2.compare(now.labels, 0, cv2.CMP_GT)
            self._ignored = _Row(letters, self._held(number, number + 1)[0])
            self._ignored_zone = cv2.bitwise_not(cv2.dilate(letters, np.ones((5, 5), np.uint8)))
            self._close(number)

    def _go_on_with_rest(self, end: int) -> bool:
        """
        Frame `end` no longer shows every row: False when a row has left and the subtitle is closed.

        Pieces of the scene that passed for letters may be gone, with every row still there.
        """
        now = self._now
        rest = self._letters_at(end) if len(self._held(end, end + BLOCK)) == BLOCK else None
        if rest is not None:
            near = cv2.dilate(cv2.compare(rest, 0, cv2.CMP_GT), np.ones((3, 3), np.uint8))
            left = cv2.bitwise_and(now.labels, near)
            count, before = cv2.countNonZero(rest), cv2.countNonZero(now.labels)
            frame, before_it = self._held(end, end + 1)[0], self._held(end - 1, end)[0]
            # Every line for itself: a long sign that stays would hide that a short line below it has changed
            known = cv2.bitwise_and(rest, _grown(now.labels))
            lines = [(k, row) for k, row in _split(rest) if self._matters(row, count)]
            other = any(_Row(row, frame).other_in(before_it) for _, row in lines)
            same = all(
                cv2.countNonZero(cv2.compare(known, k, cv2.CMP_EQ)) >= 0.85 * cv2.countNonZero(row) for k, row in lines
            ) or (
                # Glints come and go while the text stays as it is
                all(row.lit_in(frame) for row in self._main_rows(now))
                and not self._more_text(rest)
            )
            kept, rows = (np.bincount(x.ravel(), minlength=256)[1:] for x in (left, now.labels))
            gone = [cv2.compare(now.labels, k + 1, cv2.CMP_EQ) for k in np.flatnonzero(kept < 0.5 * rows).tolist()]
            # A thin outline drowns in a bright scene: the row can still be there
            whole = not any(self._matters(row, before) and not _Row(row, before_it).stands_out_in(frame) for row in gone)
            if same and not other and count >= 0.25 * before and (whole or end - now.first < SHORTEST):
                now.change(left, frame)
                return True
        if end - now.first < SHORTEST and self._drop_what_left(end):
            return True
        self._close(end)
        return False

    def _drop_what_left(self, end: int) -> bool:
        """The rows that frame `end` shows go on without the others, if they are most of the letters."""
        now, frame = self._now, self._held(end, end + 1)[0]
        lit = [letters for (_, letters), row in zip(_split(now.labels), now.rows) if row.lit_in(frame)]
        if sum(map(cv2.countNonZero, lit)) < 0.5 * cv2.countNonZero(now.labels):
            return False
        now.change(cv2.bitwise_and(now.labels, np.bitwise_or.reduce(lit)), frame)
        return True

    def _go_on_beside(self, number: int, labels: np.ndarray) -> bool:
        """False when another row has joined those on screen, which closes the subtitle."""
        now = self._now
        if not self._more_text(labels):
            return True
        size, still = cv2.countNonZero(now.labels), _grown(labels)
        for _, row in _split(now.labels) if size >= FEW * cv2.countNonZero(labels) else []:
            if self._matters(row, size) and not self._off_centre(row):
                if cv2.countNonZero(cv2.bitwise_and(row, still)) < 0.5 * cv2.countNonZero(row):
                    return True  # a line leaves before the end of the block, and that comes first
        added = _outside(labels, now.labels)
        shown = self._held(number, number + 1)[0]
        joined = _Row(cv2.compare(added, 0, cv2.CMP_GT), shown)
        earlier = self._held(max(now.first, number - STEP), number)
        if all(joined.stands_out_in(frame) for frame in earlier):
            now.change(labels, shown)  # has been there and was hard to tell from the scene
            return True
        begin = number
        for frame in reversed(self._held(max(now.first + 1, number - STEP), number)):
            if not joined.lit_in(frame):
                break
            begin -= 1
        if begin - now.first < SHORTEST:
            self._begin_again(begin, number, labels)
            return True
        self._close(begin)
        return False

    def _more_text(self, labels: np.ndarray) -> bool:
        """Whether `labels` has a row of text that is not on screen yet."""
        now = self._now
        added = _outside(labels, now.labels)
        before = cv2.countNonZero(now.labels)
        for _, piece in _split(added):
            if self._matters(piece, before):
                beside = now.labels[piece.any(axis=1)]
                if beside.any(axis=1).mean() < 0.5:
                    return True
                # A word does not join a row later, only glints of the scene do, unless the row was a glint itself
                if cv2.countNonZero(piece) > cv2.countNonZero(beside):
                    return True
                if self._off_centre(beside) and not self._off_centre(piece):
                    return True
        return False

    def _begin_again(self, begin: int, number: int, labels: np.ndarray) -> None:
        """More letters showed up at frame `begin`, so soon that they belong to the subtitle on screen."""
        now = self._now
        frames = self._held(begin, number + 1)
        before = cv2.countNonZero(now.labels)
        stays = cv2.countNonZero(cv2.bitwise_and(now.labels, _grown(labels))) >= 0.5 * before
        # What stood there before was no text
        if before < FEW * cv2.countNonZero(labels) or not (stays or self._has_line(now.labels)):
            now.first, now.start_ms = begin, frames[0].pos_ms
        now.change(labels, frames[-1])
        now.raw, now.darkest = frames[-1].crop, frames[-1].crop.copy()
        for frame in frames[:-1]:
            if now.shown_in(frame):
                cv2.min(now.darkest, frame.crop, now.darkest)

    def _main_rows(self, now: _Open) -> list[_Row]:
        """The rows of `now` without those that may be glints of the scene."""
        size = cv2.countNonZero(now.labels)
        return [row for (_, letters), row in zip(_split(now.labels), now.rows) if self._matters(letters, size)]

    def _matters(self, row: np.ndarray, size: int) -> bool:
        """
        Whether a row that joins or leaves letters of `size` pixels is taken for a line of text.

        A short one counts only right in the middle, where this kind of subtitle stands; pieces of the
        scene can be anywhere.
        """
        points = cv2.countNonZero(row)
        if points < 60 or points >= 0.3 * size:
            return points >= 60
        return not self._any_place and not self._off_centre(row)

    def _has_line(self, labels: np.ndarray) -> bool:
        """Whether one of the rows can be a whole line of a subtitle, by its size and its place."""
        size = cv2.countNonZero(labels)
        return any(self._matters(row, size) and not self._off_centre(row) for _, row in _split(labels))

    def _off_centre(self, letters: np.ndarray) -> bool:
        """Whether they cannot be a whole line of this kind of subtitle."""
        columns = np.flatnonzero(letters.any(axis=0))
        width = letters.shape[1]
        return not self._any_place and abs(columns[0] + columns[-1] + 1 - width) > 0.03 * width

    def _close(self, end: int, end_ms: int | None = None) -> None:
        now, self._now = self._now, None
        self._changed_at, self._closed_no_line = end, not self._has_line(now.labels)
        if end_ms is None:
            end_ms = self._held(end, end + 1)[0].pos_ms
        if end - now.first < SHORTEST:
            self._take_earlier_frames(now)
        if end - now.first >= SHORTEST:
            self._free_from = end
            letters = cv2.compare(now.labels, 0, cv2.CMP_GT)
            text = TrackedText(now.first, end, now.start_ms, end_ms, letters, now.raw, now.darkest, end_ms)
            self._found.append(text)
            self._last = text, now.rows


    def _take_earlier_frames(self, now: _Open) -> None:
        """A glint that came later than the text can have hidden when it began: let the largest line tell."""
        size = cv2.countNonZero(now.labels)
        rows = [
            row
            for (_, letters), row in zip(_split(now.labels), now.rows)
            if self._matters(letters, size) and not self._off_centre(letters)
        ]
        if not rows:
            return
        line = max(rows, key=lambda row: len(row.inside))
        for frame in reversed(self._held(max(self._free_from, now.first - BLOCK - STEP), now.first)):
            if not line.lit_in(frame):
                break
            now.first, now.start_ms = now.first - 1, frame.pos_ms


def _grown(labels: np.ndarray, size: int = 3) -> np.ndarray:
    return cv2.dilate(cv2.compare(labels, 0, cv2.CMP_GT), np.ones((size, size), np.uint8))


def _outside(labels: np.ndarray, known: np.ndarray) -> np.ndarray:
    """What `labels` has where `known` has nothing near."""
    return cv2.bitwise_and(labels, cv2.bitwise_not(_grown(known, 5)))


def find_letters(
    darkest: np.ndarray, brightest: np.ndarray, frame_h: int, any_place: bool = False
) -> np.ndarray | None:
    """
    Strokes of outlined letters that stand in rows, each marked with the number of its row; None without any.

    `darkest` is the lowest strongest channel of every pixel over some frames, `brightest` its highest luminance.
    """
    height, width = darkest.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.compare(darkest, FILL, cv2.CMP_GE), connectivity=8
    )
    if count < 2:
        return None
    reach = 2 * max(3, round(0.0055 * frame_h)) + 1
    outlined = cv2.dilate(cv2.compare(brightest, OUTLINE, cv2.CMP_LE), np.ones((reach, reach), np.uint8))
    near_dark = np.bincount(labels.ravel(), weights=(outlined > 0).ravel(), minlength=count)
    w, h, area = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    marks = (near_dark >= 0.85 * area) & (h <= 0.08 * frame_h) & (w <= 0.15 * width) & (area >= 4)
    marks[0] = False
    large = marks & (h >= 0.014 * frame_h) & (area >= 20) & (h >= 0.25 * w)
    if not large.any():
        return None

    def as_mask(chosen: np.ndarray, of: np.ndarray) -> np.ndarray:
        return (chosen.astype(np.uint8) * 255)[of]

    letters = as_mask(large, labels)
    rows = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, np.ones((1, max(3, round(0.03 * width))), np.uint8))
    count, row_labels, stats, _ = cv2.connectedComponentsWithStats(rows, connectivity=8)
    keep = np.zeros(count, bool)
    for k in range(1, count):
        x, y, w_row, h_row = stats[k, :4]
        middle = x + w_row / 2 - width / 2
        if not (any_place or abs(middle) <= CENTRE_OFFSET * width):
            continue
        if w_row < 0.018 * width and (any_place or w_row < 0.012 * width or abs(middle) > 0.005 * width):
            continue  # a line of a single narrow letter is right in the middle
        keep[k] = cv2.countNonZero(letters[y : y + h_row, x : x + w_row]) >= 60
    if not keep.any():
        return None
    # Dots and accents stand above and below the letters
    numbers = np.where(keep, np.cumsum(keep), 0).clip(max=255).astype(np.uint8)
    zone = cv2.dilate(numbers[row_labels], np.ones((2 * round(0.015 * frame_h) + 1, 9), np.uint8))
    return cv2.bitwise_and(zone, zone, mask=as_mask(marks, labels))

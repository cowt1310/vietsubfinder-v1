"""
Second look for subtitles, by what their letters are: bright strokes shut in by a dark outline.

The rules of original_detector.py compare all strokes of a picture and lose a short word on a scene
that is full of strokes itself (a carpet, armour, a fence). Here single letters are followed: patches that stay
bright for some frames, every pixel of which has something dark close by, standing in a row near the middle.
A scene hardly ever does that, so little else turns up. Subtitles without a dark outline are left to
the other rules.

The crops begin a little above the region. A line there counts when it goes on with a line of the region
(the second speaker of a dialogue, in a region that fits one line), so that its coming and going is noticed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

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
LEAST_HEIGHT = 0.014  # of a letter, as a share of the frame height
SPARSE = 0.4  # what has less than this share of the strokes per area of the line below it is no line above it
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
    letters_above: np.ndarray  # the same for what is above the region
    raw: np.ndarray
    darkest: np.ndarray
    # Its letters stayed on screen without a break until then: a wild scene can end it with the letters still there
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
    # The frames that show it. The last ones wait: where it ends is known some frames after the next one has begun
    late: list[tuple[int, np.ndarray]] = field(default_factory=list)
    darkest: np.ndarray | None = None  # of those that do not wait any more

    def keep_until(self, begin: int) -> None:
        """Frames before `begin` are its own for good."""
        self.darkest = self.darkest_before(begin)
        self.late = [(number, crop) for number, crop in self.late if number >= begin]

    def darkest_before(self, end: int) -> np.ndarray | None:
        darkest = None if self.darkest is None else self.darkest.copy()
        for number, crop in self.late:
            if number < end:
                darkest = crop.copy() if darkest is None else cv2.min(darkest, crop, darkest)
        return darkest

    def shown_in(self, frame: _Frame) -> bool:
        return all(row.lit_in(frame) for row in self.rows)

    def change(self, labels: np.ndarray, frame: _Frame) -> None:
        self.labels, self.rows = labels, _rows_of(labels, frame)


class LetterTracker:
    """Give it every frame in order; finished subtitles come back from `take`."""

    def __init__(self, frame_h: int, scale: float, above: int = 0) -> None:
        """The first `above` rows of the crops lie above the region."""
        self._height, self._scale = frame_h, scale
        self._edge = round(above * scale)  # first row of the region in the scaled pictures
        self._least_height = round(LEAST_HEIGHT * frame_h)
        self._frames: deque[_Frame] = deque()
        self._first = 0  # number of the oldest frame held
        self._next = 0  # block to look at next
        self._now: _Open | None = None
        self._ignored: _Row | None = None  # letters that stand there for too long
        self._ignored_zone: np.ndarray | None = None
        self._changed_at = 0  # where the last subtitle was closed
        self._closed_no_line = False  # its letters were nowhere in the middle: a glint of the scene
        self._closed: _Open | None = None  # the subtitle reported last, as it was then
        self._free_from = 0  # frames before belong to a reported subtitle
        self._found: list[TrackedText] = []
        self._last: tuple[TrackedText, list[_Row]] | None = None  # the last one, while its letters may still stand

    def add(self, pos_ms: int, crop: np.ndarray) -> None:
        small = crop
        if self._scale != 1.0:
            # Four times as fast as INTER_AREA, and as good while no pixel is skipped
            how = cv2.INTER_LINEAR if self._scale >= 0.5 else cv2.INTER_AREA
            small = cv2.resize(crop, None, fx=self._scale, fy=self._scale, interpolation=how)
        blue, green, red = cv2.split(small)
        value = cv2.max(cv2.max(blue, green), red)
        self._frames.append(_Frame(pos_ms, value, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), crop))
        if self._first + len(self._frames) >= self._next + STEP + SHORTEST:
            self._advance()

    def finish(self, end_ms: int) -> None:
        """No more frames; `end_ms` is when the last one leaves the screen."""
        last = self._first + len(self._frames)
        while self._next + BLOCK <= last:
            self._advance()
        if self._now is not None:
            self._close(last, end_ms)
        until = [frame.pos_ms for frame in self._frames][1:] + [end_ms]
        for number, (frame, next_ms) in enumerate(zip(self._frames, until), self._first):
            self._see_last_in(number, frame, next_ms)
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
            self._next = max(self._next, self._changed_at)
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
            self._see_last_in(self._first, self._frames[0], self._frames[1].pos_ms)
            self._frames.popleft()
            self._first += 1

    def _see_last_before(self, end: int) -> None:
        """The next subtitle can be over before those frames are let go."""
        if self._last is None:
            return
        begin = max(self._first, self._last[0].end)
        frames = self._held(begin, end + 1)
        for number, (frame, after) in enumerate(zip(frames, frames[1:]), begin):
            self._see_last_in(number, frame, after.pos_ms)

    def _see_last_in(self, number: int, frame: _Frame, next_ms: int) -> None:
        """`next_ms` is when the frame after it comes on screen."""
        if self._last is not None and number >= self._last[0].end:
            text, rows = self._last
            if all(row.stands_out_in(frame) for row in rows):
                text.seen_until_ms = next_ms
            else:
                self._last = None

    def _letters_at(self, number: int) -> np.ndarray | None:
        frames = self._held(number, number + BLOCK)
        darkest, dimmest, brightest = frames[0].value, frames[0].luma, frames[0].luma
        for frame in frames[1:]:
            darkest = cv2.min(darkest, frame.value)
            dimmest, brightest = cv2.min(dimmest, frame.luma), cv2.max(brightest, frame.luma)
        if self._ignored is not None:
            if self._ignored.lit_in(self._held(number, number + 1)[0]):
                darkest = cv2.bitwise_and(darkest, self._ignored_zone)
            else:
                self._ignored = self._ignored_zone = None
        return find_letters(darkest, dimmest, brightest, self._height, self._edge)

    def _held(self, begin: int, end: int) -> list[_Frame]:
        size = len(self._frames)
        return [self._frames[i] for i in range(max(0, begin - self._first), min(size, end - self._first))]

    def _begin(self, number: int, labels: np.ndarray) -> None:
        frames = self._held(number, number + BLOCK)
        middle = frames[BLOCK // 2]
        rows = _rows_of(labels, middle)
        late = [(number + i, frame.crop) for i, frame in enumerate(frames[:STEP])]
        now = _Open(number, frames[0].pos_ms, labels, rows, middle.crop, late)
        glint = self._found[-1] if self._found and self._found[-1].end == number else None
        if glint is not None:
            before, count = cv2.countNonZero(glint.letters), cv2.countNonZero(labels[self._edge :])
            a_line = self._closed_no_line and self._has_line(labels) and count >= FEW * before
            if before >= FEW * count and not a_line:
                glint = None  # this was a subtitle, and its frames are its own
        free_from = self._free_from if glint is None else glint.first
        main = self._main_rows(now)
        for frame in reversed(self._held(max(free_from, number - BLOCK - STEP), number)):
            if not all(row.lit_in(frame) for row in main):
                break
            now.first, now.start_ms = now.first - 1, frame.pos_ms
        if glint is not None and now.first < glint.end:
            self._cut_off(glint, now)
        self._see_last_before(now.first)
        self._now = now

    def _cut_off(self, glint: TrackedText, now: _Open) -> None:
        """A piece of the scene passed for letters until after the subtitle `now` had begun: that one goes first."""
        self._free_from = now.first
        glint.end, glint.end_ms = now.first, now.start_ms
        glint.seen_until_ms = min(glint.seen_until_ms, now.start_ms)
        self._last = None
        if glint.end <= glint.first:
            self._found.pop()
        else:
            own = self._closed.darkest_before(glint.end)
            glint.darkest = glint.darkest if own is None else own

    def _follow(self, number: int, labels: np.ndarray | None) -> None:
        now, frames = self._now, self._held(number, number + STEP)
        # What the whole block shows comes first: it may be a line that joined a glint which leaves in this block
        if labels is not None and now.shown_in(frames[0]) and not self._go_on_beside(number, labels):
            return
        for i, frame in enumerate(frames):
            if not now.shown_in(frame) and not self._go_on_with_rest(number + i):
                return
        now.keep_until(number - BLOCK - STEP)
        now.late += [(number + i, frame.crop) for i, frame in enumerate(frames) if now.shown_in(frame)]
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
        now, new_line = self._now, False
        rest = self._letters_at(end) if len(self._held(end, end + BLOCK)) == BLOCK else None
        if rest is not None:
            left = cv2.bitwise_and(now.labels, _grown(rest))
            count, before = cv2.countNonZero(rest), cv2.countNonZero(now.labels)
            frame, before_it = self._held(end, end + 1)[0], self._held(end - 1, end)[0]
            # Every line for itself: a long sign that stays would hide that a short line below it has changed
            known = cv2.bitwise_and(rest, _grown(now.labels))
            lines = [(k, row) for k, row in _split(rest) if self._matters(row, rest)]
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
            there = [_Row(row, before_it).stands_out_in(frame) for row in gone]
            whole = not any(self._matters(row, now.labels) and not still for row, still in zip(gone, there))
            for row, still in zip(gone, there):
                if still:  # the block reaches into the next subtitle, and shows only what both have in common
                    left = cv2.max(left, cv2.bitwise_and(now.labels, row))
            some = count >= 0.25 * before and self._in_region(left).any()
            if same and not other and some and (whole or end - now.first < SHORTEST):
                now.change(left, frame)
                return True
            new_line = other or self._more_text(rest)
        if end - now.first < SHORTEST and self._drop_what_left(end):
            return True
        self._close(end if new_line else end + self._frames_of_the_rest(end))
        return False

    def _frames_of_the_rest(self, end: int) -> int:
        """For how many frames from `end` on the longest line stays, if those are too few for a subtitle of their own."""
        line = self._longest_line(self._now)
        if line is None:
            return 0
        frames = enumerate(self._held(end, end + SHORTEST))
        count = next((i for i, frame in frames if not line.lit_in(frame)), SHORTEST)
        return count if count < SHORTEST else 0

    def _drop_what_left(self, end: int) -> bool:
        """The rows that frame `end` shows go on without the others, if they are most of the letters."""
        now, frame = self._now, self._held(end, end + 1)[0]
        lit = [letters for (_, letters), row in zip(_split(now.labels), now.rows) if row.lit_in(frame)]
        if sum(map(cv2.countNonZero, lit)) < 0.5 * cv2.countNonZero(now.labels):
            return False
        labels = cv2.bitwise_and(now.labels, np.bitwise_or.reduce(lit))
        if not self._in_region(labels).any():
            return False
        now.change(labels, frame)
        return True

    def _go_on_beside(self, number: int, labels: np.ndarray) -> bool:
        """False when another row has joined those on screen, which closes the subtitle."""
        now = self._now
        if not self._more_text(labels):
            return True
        size, still = cv2.countNonZero(now.labels), _grown(labels)
        for _, row in _split(now.labels) if size >= FEW * cv2.countNonZero(labels) else []:
            if self._is_line(row, now.labels):
                if cv2.countNonZero(cv2.bitwise_and(row, still)) < 0.5 * cv2.countNonZero(row):
                    return True  # a line leaves before the end of the block, and that comes first
        added = _outside(labels, now.labels)
        shown = self._held(number, number + 1)[0]
        joined = _Row(cv2.compare(added, 0, cv2.CMP_GT), shown)
        earlier = self._held(now.first, number)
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
        for _, piece in _split(added):
            if self._matters(piece, now.labels):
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
        # What stood there before was no text
        if cv2.countNonZero(now.labels) < FEW * cv2.countNonZero(labels) or not self._has_line(now.labels):
            now.first, now.start_ms = begin, frames[0].pos_ms
        now.change(labels, frames[-1])
        now.raw, now.darkest = frames[-1].crop, None
        shown = [(number, frames[-1])] + [(begin + i, x) for i, x in enumerate(frames[:-1]) if now.shown_in(x)]
        now.late = [(i, frame.crop) for i, frame in shown]

    def _main_rows(self, now: _Open) -> list[_Row]:
        """The rows of `now` without those that may be glints of the scene."""
        return [row for (_, letters), row in zip(_split(now.labels), now.rows) if self._matters(letters, now.labels)]

    def _matters(self, row: np.ndarray, labels: np.ndarray) -> bool:
        """
        Whether a row that joins or leaves those of `labels` is taken for a line of text.

        A short one counts only right in the middle, where this kind of subtitle stands, or where a longer line
        above or below it begins; pieces of the scene can be anywhere.
        """
        points = cv2.countNonZero(row)
        if points < 60 or points >= 0.3 * cv2.countNonZero(labels):
            return points >= 60
        return not self._off_centre(row) or _begins_with_another(row, labels)

    def _has_line(self, labels: np.ndarray) -> bool:
        """Whether one of the rows can be a whole line of a subtitle, by its size and its place."""
        return any(self._is_line(row, labels) for _, row in _split(labels))

    def _is_line(self, row: np.ndarray, labels: np.ndarray) -> bool:
        return self._matters(row, labels) and not self._off_centre(row)

    def _longest_line(self, now: _Open) -> _Row | None:
        rows = [row for (_, letters), row in zip(_split(now.labels), now.rows) if self._is_line(letters, now.labels)]
        return max(rows, key=lambda row: len(row.inside), default=None)

    def _off_centre(self, letters: np.ndarray) -> bool:
        """Whether they cannot be a whole line of this kind of subtitle."""
        columns = np.flatnonzero(letters.any(axis=0))
        width = letters.shape[1]
        return abs(columns[0] + columns[-1] + 1 - width) > 0.03 * width

    def _close(self, end: int, end_ms: int | None = None) -> None:
        now, self._now = self._now, None
        self._changed_at, self._closed_no_line = end, not self._has_line(now.labels)
        if end_ms is None:
            end_ms = self._held(end, end + 1)[0].pos_ms
        if end - now.first < SHORTEST:
            self._take_earlier_frames(now)
        if end - now.first >= SHORTEST:
            self._free_from = end
            letters, above = self._in_region(now.labels), _marked(now.labels > 0)[: self._edge]
            darkest = now.darkest_before(end)
            darkest = now.raw.copy() if darkest is None else darkest
            text = TrackedText(now.first, end, now.start_ms, end_ms, letters, above, now.raw, darkest, end_ms)
            self._found.append(text)
            self._last, self._closed = (text, now.rows), now

    def _in_region(self, labels: np.ndarray) -> np.ndarray:
        """The strokes inside the region, without the tails of a line above it."""
        inside = np.unique(labels[self._edge + self._least_height :])
        return _marked(np.isin(labels[self._edge :], inside[inside > 0]))

    def _take_earlier_frames(self, now: _Open) -> None:
        """A glint that came later than the text can have hidden when it began: let the largest line tell."""
        line = self._longest_line(now)
        if line is None:
            return
        for frame in reversed(self._held(max(self._free_from, now.first - BLOCK - STEP), now.first)):
            if not line.lit_in(frame):
                break
            now.first, now.start_ms = now.first - 1, frame.pos_ms


def _marked(where: np.ndarray) -> np.ndarray:
    return where.astype(np.uint8) * 255


def _grown(labels: np.ndarray, size: int = 3) -> np.ndarray:
    return cv2.dilate(cv2.compare(labels, 0, cv2.CMP_GT), np.ones((size, size), np.uint8))


def _outside(labels: np.ndarray, known: np.ndarray) -> np.ndarray:
    """What `labels` has where `known` has nothing near."""
    return cv2.bitwise_and(labels, cv2.bitwise_not(_grown(known, 5)))


def find_letters(
    darkest: np.ndarray, dimmest: np.ndarray, brightest: np.ndarray, frame_h: int, edge: int = 0
) -> np.ndarray | None:
    """
    Strokes of outlined letters that stand in rows, each marked with the number of its row; None without any.

    `darkest` is the lowest strongest channel of every pixel over some frames, `dimmest` and `brightest` are its
    lowest and highest luminance.
    What stands above row `edge` counts only as the upper line of a subtitle below it.
    """
    height, width = darkest.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.compare(darkest, FILL, cv2.CMP_GE), connectivity=8
    )
    if count < 2:
        return None
    reach = 2 * max(3, round(0.0055 * frame_h)) + 1
    around = cv2.erode(brightest, np.ones((reach, reach), np.uint8))
    # A pure red scene is as bright as letters in one channel and as dark as an outline in luminance
    outlined = cv2.compare(around, cv2.min(OUTLINE, cv2.multiply(dimmest, 0.6)), cv2.CMP_LE)
    near_dark = np.bincount(labels.ravel(), weights=(outlined > 0).ravel(), minlength=count)
    w, h, area = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_AREA]
    marks = (near_dark >= 0.85 * area) & (h <= 0.08 * frame_h) & (w <= 0.15 * width) & (area >= 4)
    marks[0] = False
    large = marks & (h >= LEAST_HEIGHT * frame_h) & (area >= 20) & (h >= 0.25 * w)
    if not large.any():
        return None

    def as_mask(chosen: np.ndarray, of: np.ndarray) -> np.ndarray:
        return (chosen.astype(np.uint8) * 255)[of]

    letters = as_mask(large, labels)
    rows = cv2.morphologyEx(letters, cv2.MORPH_CLOSE, np.ones((1, max(3, round(0.03 * width))), np.uint8))
    count, row_labels, stats, _ = cv2.connectedComponentsWithStats(rows, connectivity=8)
    points = np.zeros(count, int)
    for k in range(1, count):
        x, y, w_row, h_row = stats[k, :4]
        middle = x + w_row / 2 - width / 2
        if abs(middle) > CENTRE_OFFSET * width:
            continue
        if w_row < 0.018 * width and (w_row < 0.012 * width or abs(middle) > 0.005 * width):
            continue  # a line of a single narrow letter is right in the middle
        points[k] = cv2.countNonZero(letters[y : y + h_row, x : x + w_row])
    keep = points >= 60
    if edge:
        keep[_signs_above(stats, points, np.flatnonzero(keep).tolist(), edge, frame_h)] = False
    if not keep.any():
        return None
    # Dots and accents stand above and below the letters
    numbers = np.where(keep, np.cumsum(keep), 0).clip(max=255).astype(np.uint8)
    zone = cv2.dilate(numbers[row_labels], np.ones((2 * round(0.015 * frame_h) + 1, 9), np.uint8))
    return cv2.bitwise_and(zone, zone, mask=as_mask(marks, labels))


def _signs_above(stats: np.ndarray, points: np.ndarray, rows: list[int], edge: int, frame_h: int) -> list[int]:
    """
    Which of the `rows` stand above `edge`, the top of the region, without going on with a subtitle in it.

    A subtitle of two lines grows upwards: the upper line follows closely, is about as high, has the same middle or
    the same left side, and as many strokes for its size. Ornaments of the scene have few.
    """
    lines: list[list] = []  # left, top, right, bottom, density and the rows (its pieces), the lowest line first
    for k in sorted(rows, key=lambda k: -(stats[k, cv2.CC_STAT_TOP] + stats[k, cv2.CC_STAT_HEIGHT])):
        x, y, w, h = stats[k, :4].tolist()
        density = points[k] / (w * h)
        for line in lines:
            if min(y + h, line[3]) - max(y, line[1]) > 0.5 * min(h, line[3] - line[1]):
                line[:4] = min(x, line[0]), min(y, line[1]), max(x + w, line[2]), max(y + h, line[3])
                line[4] = max(density, line[4])  # the letters tell, not the ornaments beside them
                line[5].append(k)
                break
        else:
            lines.append([x, y, x + w, y + h, density, [k]])
    known, signs = [], []
    for line in lines:
        below = [low for low in known if _next_to(line, low)]
        sparse = [line[4] < SPARSE * low[4] for low in below]
        if line[1] >= edge:
            goes_on = True
        elif line[3] - edge >= LEAST_HEIGHT * frame_h:  # the edge can cut a line, but an ornament can reach over it too
            goes_on = not any(sparse)
        else:
            goes_on = any(_aligned(line, low) and not few for low, few in zip(below, sparse))
        if goes_on:
            known.append(line)
        else:
            signs += line[5]
    return signs


def _aligned(line: list, low: list) -> bool:
    height = line[3] - line[1]
    return abs(line[0] + line[2] - low[0] - low[2]) <= 2 * height or abs(line[0] - low[0]) <= 0.5 * height


def _next_to(line: list, low: list) -> bool:
    """Whether `line` is right above `low` and about as high."""
    height, height_low = line[3] - line[1], low[3] - low[1]
    larger = max(height, height_low)
    return 2 * min(height, height_low) >= larger and -0.5 * larger <= low[1] - line[3] <= 1.6 * larger


def _begins_with_another(row: np.ndarray, labels: np.ndarray) -> bool:
    """Whether a longer line of `labels` right above or below `row` begins on the same column."""
    box = cv2.boundingRect(row)
    line = [box[0], box[1], box[0] + box[2], box[1] + box[3]]
    for _, other in _split(labels):
        x, y, w, h = cv2.boundingRect(other)
        known = [x, y, x + w, y + h]
        if w > box[2] and abs(x - box[0]) <= 0.3 * h and (_next_to(line, known) or _next_to(known, line)):
            return True
    return False

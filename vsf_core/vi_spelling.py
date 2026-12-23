"""
Decides between spellings that look almost the same to the Vietnamese recognizer.

AsterNet picks the best letter for every column of the picture on its own. With small or blurred
accents that gives syllables that do not exist ("khộng", "Ghắc") or do not fit ("cô đãng nhớ ai")
although the right spelling was nearly as likely. Here every word is weighed again against its
look-alikes: the probability that the recognizer gives to the whole word in most readings of the
line, what another recognizer saw (vi_witness), and how well the syllable follows the one before it.
Usual words win only where the picture leaves it open.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import re
import unicodedata

import numpy as np

from vsf_core.vi_context import START, log_frequency, log_prob
from vsf_core.vi_marks import Marks, count_marks, fits
from vsf_core.vi_syllables import LOG_FREQUENCY
from vsf_core.vi_witness import heard_letters, support

WEIGHT = 0.45  # of the language against the picture
WEIGHT_OF_COUNTED = 0.25  # the same for a word whose marks were counted: it was easy to see
WITNESS = 0.5  # of the letters that the multilingual recognizer reports against the picture
NAME_WEIGHT = 0.1  # the same for names, which seldom are the most usual word
DISAGREES = -2.0  # support of the other recognizer below which a certain word is looked at again
CERTAIN = -0.01  # mean log probability from which a word needs no second look
GAP = 0.003  # probability of a space from which two letters may belong to different words
HOPELESS = 12.0  # a spelling this much less likely in the picture is not considered
WRONG_MARKS = 8.0  # taken off a spelling that has more or fewer marks above it than the picture
_LETTERS = "abcdeghiklmnopqrstuvxy"
_WORD = re.compile(r"(\W*)(\w+)(\W*)")
_MARKS = "\"'“”‘’([{-–.,!?:;…"


def _plain(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.lower().replace("đ", "d"))
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


_BY_PLAIN: dict[str, list[str]] = defaultdict(list)
for _syllable in LOG_FREQUENCY:
    _BY_PLAIN[_plain(_syllable)].append(_syllable)


@lru_cache(maxsize=4096)
def _look_alikes(word: str) -> tuple[str, ...]:
    """Known syllables with the same letters but other accents; one letter may differ if `word` is unknown."""
    plain = _plain(word)
    forms = {plain}
    if word not in LOG_FREQUENCY:
        for i in range(len(plain) + 1):
            forms.update(plain[:i] + c + plain[i:] for c in _LETTERS)
            if i < len(plain):
                forms.add(plain[:i] + plain[i + 1 :])
                forms.update(plain[:i] + c + plain[i + 1 :] for c in _LETTERS)
    return tuple(sorted({s for form in forms for s in _BY_PLAIN.get(form, ())} - {word}))


def unknown_words(text: str) -> int:
    """How many words are no Vietnamese syllable."""
    return sum(word not in LOG_FREQUENCY for word in re.findall(r"[^\W\d_]+", text.lower()))


def _may_be_word(text: str) -> bool:
    return _plain(text.strip(_MARKS)) in _BY_PLAIN


def ctc_log_prob(log_probs: np.ndarray, ids: list[int]) -> float:
    """Log probability of the letters `ids` over all their alignments; index 0 is the blank."""
    if len(log_probs) == 0:
        return -np.inf
    states = np.zeros(2 * len(ids) + 1, np.int64)
    states[1::2] = ids
    may_skip_blank = (states[2:] != 0) & (states[2:] != states[:-2])
    alpha = np.full(len(states), -1e30)
    alpha[:2] = log_probs[0, states[:2]]
    for step in log_probs[1:]:
        reached = alpha.copy()
        reached[1:] = np.logaddexp(reached[1:], alpha[:-1])
        reached[2:] = np.logaddexp(reached[2:], np.where(may_skip_blank, alpha[:-2], -1e30))
        alpha = reached + step[states]
    return float(np.logaddexp.reduce(alpha[-2:]))


class Speller:
    """Weighs the words of a line against their look-alikes; `chars` is the recognizer's alphabet."""

    def __init__(self, chars: list[str]) -> None:
        self._ids = {c: i for i, c in enumerate(chars)}

    def _word_spans(self, log_probs: np.ndarray) -> list[tuple[int, int]]:
        """Time steps of every word, going by the most likely letter of each step."""
        spans = []
        start, has_letter = 0, False
        best = log_probs.argmax(axis=1).tolist()
        for t, char in enumerate([*best, self._ids[" "]]):
            if char == self._ids[" "]:
                if has_letter:
                    spans.append((start, t))
                start, has_letter = t + 1, False
            elif char != 0:
                has_letter = True
        return spans

    def _letters_in_time(self, log_probs: np.ndarray) -> list[tuple[int, int]]:
        """First and last time step of every letter or mark the recognizer reads, spaces left out."""
        letters: list[tuple[int, int]] = []
        previous = 0
        for t, char in enumerate(log_probs.argmax(axis=1).tolist()):
            if char not in (0, self._ids[" "]):
                if char == previous:
                    letters[-1] = (letters[-1][0], t)
                else:
                    letters.append((t, t))
            previous = char
        return letters

    def _cut(self, log_probs: np.ndarray, words: list[str]) -> list[np.ndarray] | None:
        """The part of a reading that shows each word; None when the reading does not fit the words."""
        spans = self._word_spans(log_probs)
        if len(spans) != len(words):
            # Other spaces than in `words`: go by the number of letters
            letters = self._letters_in_time(log_probs)
            if len(letters) != sum(map(len, words)):
                return None
            spans, i = [], 0
            for word in words:
                begin = letters[i - 1][1] + 1 if i else 0
                i += len(word)
                spans.append((begin, letters[i][0] if i < len(letters) else len(log_probs)))
        return [log_probs[a:b] for a, b in spans]

    def _with_missing_spaces(self, words: list[str], runs: list[np.ndarray]) -> list[str]:
        """Split words that do not exist where a reading saw a hint of a space ("vịnày" -> "vị này")."""
        total = sum(map(len, words))
        aligned = [(log_probs, letters) for log_probs in runs if len(letters := self._letters_in_time(log_probs)) == total]
        result: list[str] = []
        position = 0
        for word in words:
            first, position = position, position + len(word)
            core = word.strip(_MARKS).lower()
            if core in LOG_FREQUENCY or core.isascii() or not core.isalpha() or not aligned:
                result.append(word)
                continue
            gaps = [
                i
                for i in range(1, len(word))
                if max(
                    float(p[at[first + i - 1][1] : at[first + i][0] + 1, self._ids[" "]].max()) for p, at in aligned
                )
                >= np.log(GAP)
            ]
            result += self._split(word, gaps)
        return result

    @staticmethod
    def _split(word: str, gaps: list[int]) -> list[str]:
        """Split at as many of the gaps as possible so that every part may be a syllable."""
        for count in range(min(len(gaps), 5), 0, -1):
            for chosen in combinations(gaps, count):
                parts = [word[a:b] for a, b in zip((0, *chosen), (*chosen, len(word)))]
                if all(map(_may_be_word, parts)):
                    return parts
        return [word]

    def respell(
        self, text: str, runs: list[tuple[str, np.ndarray]], line: np.ndarray | None = None, other: str = ""
    ) -> str:
        """
        `text` with doubtful words replaced.

        runs: (greedy text, log probabilities) of readings of this line; line: its cleaned picture;
        other: what the multilingual recognizer reads.
        """
        readings = [log_probs for read, log_probs in runs if _plain(read)[:1]]
        words = self._with_missing_spaces(text.split(), readings)
        usable = [pieces for log_probs in readings if (pieces := self._cut(log_probs, words)) is not None]
        if not usable:
            return " ".join(words)
        marks = [None] * len(words) if line is None else count_marks(line, words)
        others = unicodedata.normalize("NFC", other).split()
        if len(others) != len(words):
            others = [""] * len(words)
        options = [self._options(word, [r[i] for r in usable], marks[i], others[i]) for i, word in enumerate(words)]
        names = _names(words)
        # Most likely sequence: for every possible last syllable the best way to get there
        paths: dict[str, tuple[float, list[str]]] = {START: (0.0, [])}
        for choices, is_name, seen in zip(options, names, marks):
            weight = WEIGHT if seen is None else WEIGHT_OF_COUNTED
            reached: dict[str, tuple[float, list[str]]] = {}
            for spelling, syllable, look in choices:
                score, path = max(
                    (
                        (before + look + _language(previous, syllable, is_name, weight), path)
                        for previous, (before, path) in paths.items()
                    ),
                    key=lambda p: p[0],
                )
                last = START if not spelling[-1].isalnum() else syllable
                if last not in reached or score > reached[last][0]:
                    reached[last] = (score, [*path, spelling])
            paths = reached
        return " ".join(max(paths.values(), key=lambda p: p[0])[1])

    def _options(
        self, word: str, pieces: list[np.ndarray], marks: Marks | None, other: str
    ) -> list[tuple[str, str, float]]:
        """
        Possible spellings of a word: (as written, bare syllable or "", log probability in the picture).

        other: the word as the multilingual recognizer has it, "" if unknown.
        """
        parts = _WORD.fullmatch(word)
        if parts is None or not parts[2].isalpha() or any(c not in self._ids for c in word):
            return [(word, "", 0.0)]
        before, core, after = parts.groups()
        other = other.strip(_MARKS).lower()
        heard = heard_letters(core.lower(), other) if other else []
        usual = support(core.lower(), heard)

        def seen(candidate: str) -> float:
            ids = [self._ids[c] for c in before + candidate + after]
            look = float(np.median([max(ctc_log_prob(p, ids), -40.0) for p in pieces]))
            if marks is not None and not fits(candidate, marks):
                look -= WRONG_MARKS
            if len(heard) == len(candidate):
                look += WITNESS * (support(candidate.lower(), heard) - usual)
            return look

        look = seen(core)
        options = [(word, core.lower(), look)]
        if look > CERTAIN and usual > DISAGREES:
            return options
        candidates = _look_alikes(core.lower())
        if other in LOG_FREQUENCY and len(other) == len(core) and other not in candidates and other != core.lower():
            candidates = (*candidates, other)
        for syllable in candidates:
            written = syllable
            if core.isupper() and len(core) > 1:
                written = syllable.upper()
            elif core[0].isupper() and not (core[0] == "I" and syllable[0] == "l"):  # I and l look the same
                written = syllable[0].upper() + syllable[1:]
            if any(c not in self._ids for c in written):
                continue
            score = seen(written)
            if score > look - HOPELESS:
                options.append((before + written + after, syllable, score))
        return options


def _names(words: list[str]) -> list[bool]:
    """Which words are part of a name: a capital inside a clause, or at its start before another capital."""
    capital = [w.strip(_MARKS)[:1].isupper() for w in words]
    if all(w.upper() == w for w in words):
        return [False] * len(words)
    names = []
    for i, word in enumerate(words):
        starts_clause = i == 0 or words[i - 1][-1] in ".!?:"
        followed = i + 1 < len(words) and capital[i + 1] and word[-1].isalnum()
        names.append(capital[i] and (not starts_clause or followed))
    return names


def _language(previous: str, syllable: str, is_name: bool, weight: float) -> float:
    if not syllable:
        return 0.0
    return NAME_WEIGHT * log_frequency(syllable) if is_name else weight * log_prob(previous, syllable)

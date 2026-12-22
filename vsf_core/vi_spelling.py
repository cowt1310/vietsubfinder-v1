"""
Decides between spellings that look almost the same to the Vietnamese recognizer.

AsterNet picks the best letter for every column of the picture on its own. With small or blurred
accents that gives syllables that do not exist ("khộng", "Ghắc") although the right spelling was
nearly as likely. Here every word is weighed again against its look-alikes: the probability that
the recognizer gives to the whole word, averaged over all readings of the line, plus how common the
syllable is in Vietnamese. Common words win only where the picture leaves it open.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import re
import unicodedata

import numpy as np

from vsf_core.vi_syllables import LOG_FREQUENCY

UNKNOWN = -7.0  # log frequency of a syllable that is not in the list; the rarest listed one has -6
WEIGHT = 0.8  # of the syllable frequency against the picture
CERTAIN = -0.01  # mean log probability from which a word needs no second look
# In period films "ngươi" is as common as "người", and the picture alone has to decide between them
_FREQUENCY = {**LOG_FREQUENCY, "ngươi": LOG_FREQUENCY["người"]}
_LETTERS = "abcdeghiklmnopqrstuvxy"
_WORD = re.compile(r"(\W*)(\w+)(\W*)")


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

    def respell(self, text: str, runs: list[tuple[str, np.ndarray]]) -> str:
        """`text` with doubtful words replaced; runs: (greedy text, log probabilities) of readings of this line."""
        words = text.split()
        usable = []
        for read, log_probs in runs:
            if len(read.split()) != len(words) or _plain(read)[:1] == "":
                continue
            spans = self._word_spans(log_probs)
            if len(spans) == len(words):
                usable.append([log_probs[a:b] for a, b in spans])
        if not usable:
            return text
        return " ".join(self._choose(word, [run[i] for run in usable]) for i, word in enumerate(words))

    def _choose(self, word: str, pieces: list[np.ndarray]) -> str:
        parts = _WORD.fullmatch(word)
        if parts is None or not parts[2].isalpha() or any(c not in self._ids for c in word):
            return word
        before, core, after = parts.groups()

        def seen(candidate: str) -> float:
            ids = [self._ids[c] for c in before + candidate + after]
            return sum(max(ctc_log_prob(p, ids), -40.0) for p in pieces) / len(pieces)

        def frequency(candidate: str) -> float:
            return WEIGHT * _FREQUENCY.get(candidate.lower(), UNKNOWN)

        look = seen(core)
        if look > CERTAIN:
            return word
        best, best_score = core, look + frequency(core)
        for other in _look_alikes(core.lower()):
            if core.isupper() and len(core) > 1:
                other = other.upper()
            elif core[0].isupper() and not (core[0] == "I" and other[0] == "l"):  # I and l look the same
                other = other[0].upper() + other[1:]
            if frequency(other) <= best_score or any(c not in self._ids for c in other):
                continue  # cannot win even if the picture showed it perfectly
            score = seen(other) + frequency(other)
            if score > best_score:
                best, best_score = other, score
        return before + best + after

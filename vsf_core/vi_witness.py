"""
What the multilingual recognizer has to say about the accents of a word.

It does not know every Vietnamese letter: "lưỡi" becomes "lưi". But the letters that it does know it
reads one by one, without a habit of usual words, where AsterNet may turn "chinh" into "chính".
"""

from __future__ import annotations

from functools import lru_cache
import math
import unicodedata

import numpy as np

KNOWN = frozenset("aàáâãăeèéêiìíoòóôõơuùúũưyýdđ")  # come out as they are, nearly always
# How often in a hundred lines the others, and some of these, come out as which letter ("-": left out);
# counted in 1778 lines of six episodes with manual subtitles
_COUNTED = """
ã:ã83 å8 ā4 ă2 a2 -2|ă:ă90 ǎ7 -1 å1|ạ:-95 a3 ą2|ả:-63 å15 à12 á9|ấ:-97 â2|ầ:-98 à2|ắ:-82 å12 á5 a2|ằ:-95 à5
đ:đ94 d6|ê:ê93 -6|ẻ:ė90 é5 -2 e2|ẽ:-64 ē27 ê4 ë4 ě2|ể:-95 é4|ễ:-91 ê9
ì:ì78 i21|í:í86 i14|ĩ:ī52 ĩ40 î4 ǐ4|ỉ:i97 í3|ị:-97 i3
ò:ò81 ồ12 -4 ô1 o1|ô:ô93 -4 ồ2 o1|õ:õ68 ô14 o14 ồ5|ơ:ơ91 o8|ọ:-91 o9|ỏ:-77 ò20 o3|ố:-93 ô6|ồ:ồ80 -16 ò2|ỗ:-57 ồ43|ớ:-97 ó2|ỡ:-64 õ36
ù:ù84 -9 u4 ū4|ũ:ũ55 ū28 -9 ů7 ü1|ư:ư78 u21|ụ:-98 u2|ủ:-89 ú8 u1|ứ:-88 ú10 u1|ừ:-94 i1 u1 ù1 ư1
ý:ý84 y12 -4|ỷ:-76 ý18 y6
"""
_OFTEN = {
    entry[0]: {seen[0]: int(seen[1:]) / 100 for seen in entry[2:].split()}
    for entry in _COUNTED.strip().replace("\n", "|").split("|")
}
_NEVER = 0.01  # what was not counted can still happen


@lru_cache(maxsize=4096)
def _log_share(letter: str, seen: str) -> float:
    seen = seen or "-"
    if letter in _OFTEN:
        share = _OFTEN[letter].get(seen, 0.0)
    else:
        share = float(seen == (letter if letter in KNOWN or not letter.isalpha() or letter.isascii() else "-"))
    return math.log(max(_NEVER, share))


def _bare(letter: str) -> str:
    return unicodedata.normalize("NFD", letter)[0].replace("đ", "d")


def heard_letters(word: str, heard: str) -> list[str]:
    """For every letter of `word` the one in `heard` that stands for it, "" where it was left out."""
    n, m = len(word), len(heard)
    other = [[1.5 * (_bare(a) != _bare(b)) for b in heard] for a in word]
    cost = np.zeros((n + 1, m + 1))
    cost[:, 0], cost[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(n):
        for j in range(m):
            cost[i + 1, j + 1] = min(cost[i, j] + other[i][j], cost[i, j + 1] + 1, cost[i + 1, j] + 1)
    letters = [""] * n
    i, j = n, m
    while i and j:
        if cost[i, j] == cost[i - 1, j - 1] + other[i - 1][j - 1]:
            i, j = i - 1, j - 1
            letters[i] = heard[j]
        elif cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return letters


def support(word: str, heard: list[str]) -> float:
    """Log probability that the recognizer reports these letters for the letters of `word`."""
    return max(-12.0, sum(map(_log_share, word, heard)))

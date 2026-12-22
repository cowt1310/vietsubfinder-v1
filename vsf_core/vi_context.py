"""
How likely a Vietnamese syllable is after the one before it.

The pair counts in vi_bigrams.npz come from the Vietnamese Wikipedia (Wiki40B, Creative Commons
Attribution-ShareAlike 3.0, https://creativecommons.org/licenses/by-sa/3.0/); the file is available
under the same licence. scripts/build_vi_bigrams.py makes it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from vsf_core.vi_syllables import LOG_FREQUENCY

TABLE_PATH = Path(__file__).with_name("vi_bigrams.npz")
START = "<s>"  # stands before the first syllable of a clause
OUTPUT_STEPS = 4  # counts are stored as round(4 * log2(count))
UNKNOWN = -8.0  # log10 frequency of a syllable that is not in the list; the rarest listed one has -6.5
_BACK_OFF = 1.0  # weight of the plain syllable frequency, per different syllable seen after the first one
_LN10 = float(np.log(10.0))
# In period films "ngươi" is as common as "người", and the picture alone has to decide between them
_SAME_AS = {"ngươi": "người"}


def log_frequency(syllable: str) -> float:
    """Natural logarithm of the share of this syllable in Vietnamese text."""
    return _LN10 * LOG_FREQUENCY.get(_SAME_AS.get(syllable, syllable), UNKNOWN)


@lru_cache(maxsize=1)
def _table() -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(TABLE_PATH, allow_pickle=False) as data:
        index = {s: i for i, s in enumerate(data["syllables"].tolist())}
        return index, data["totals"], data["starts"], data["second"], data["level"]


@lru_cache(maxsize=65536)
def log_prob(previous: str, syllable: str) -> float:
    """Natural logarithm of the probability that `syllable` follows `previous` (or START)."""
    index, totals, starts, second, level = _table()
    previous, syllable = _SAME_AS.get(previous, previous), _SAME_AS.get(syllable, syllable)
    i = index.get(previous)
    if i is None or totals[i] == 0:
        return log_frequency(syllable)
    begin, end = int(starts[i]), int(starts[i + 1])
    count, j = 0.0, index.get(syllable)
    if j is not None:
        at = begin + int(np.searchsorted(second[begin:end], j))
        if at < end and second[at] == j:
            count = 2.0 ** (level[at] / OUTPUT_STEPS)
    back_off = _BACK_OFF * max(1, end - begin)
    total = float(totals[i])
    return float(np.log((count + back_off * np.exp(log_frequency(syllable))) / (total + back_off)))

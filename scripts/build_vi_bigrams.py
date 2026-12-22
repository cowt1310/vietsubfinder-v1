"""
Builds vsf_core/vi_bigrams.npz: how often one Vietnamese syllable follows another.

Source: Vietnamese part of Wiki40B (Wikipedia, CC BY-SA 3.0), the training files of
https://storage.googleapis.com/tfds-data/datasets/wiki40b/vi/1.3.0/ ; only pair counts are kept.

The words of several syllables come from the word list of pyvi (MIT License, Copyright (c) 2016
Viet-Trung Tran), the file pyvi/models/words.txt of https://pypi.org/project/pyvi/ .

    python scripts/build_vi_bigrams.py words.txt wiki40b-train.tfrecord-0000?-of-00004
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import struct
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vsf_core.vi_context import OUTPUT_STEPS, TABLE_PATH, START  # noqa: E402
from vsf_core.vi_syllables import LOG_FREQUENCY  # noqa: E402

MIN_COUNT = 5
_TOKEN = re.compile(r"_START_\w+_|_NEWLINE_|[^\W\d_]+|[^\w\s]|\d+")


def count_pairs(path: str) -> Counter:
    data = Path(path).read_bytes()
    pairs: Counter = Counter()
    position = 0
    while position < len(data):  # TFRecord: length, checksum, record, checksum
        size = struct.unpack("<Q", data[position : position + 8])[0]
        record = data[position + 12 : position + 12 + size]
        position += 16 + size
        text = record[max(0, record.find(b"_START_")) :].decode("utf-8", "ignore")
        previous = START
        for token in _TOKEN.findall(unicodedata.normalize("NFC", text)):
            token = token.lower()
            if token in LOG_FREQUENCY:
                if previous is not None:
                    pairs[previous, token] += 1
                previous = token
            else:  # after a mark or a number starts a new clause; after a foreign word nothing is known
                previous = None if token.isalpha() else START
    return pairs


def pairs_in_words(path: str) -> list[tuple[str, str]]:
    """Neighbouring syllables of every word in the list."""
    pairs = set()
    for line in unicodedata.normalize("NFC", Path(path).read_text(encoding="utf-8")).lower().splitlines():
        syllables = line.split()
        pairs.update(p for p in zip(syllables, syllables[1:]) if p[0] in LOG_FREQUENCY and p[1] in LOG_FREQUENCY)
    return sorted(pairs)


def main(word_list: str, paths: list[str]) -> None:
    pairs: Counter = Counter()
    with ProcessPoolExecutor() as pool:
        for part in pool.map(count_pairs, paths):
            pairs.update(part)
    syllables = [START, *LOG_FREQUENCY]
    index = {s: i for i, s in enumerate(syllables)}
    totals = np.zeros(len(syllables), np.int64)
    for (previous, _), n in pairs.items():
        totals[index[previous]] += n
    kept = sorted((index[a], index[b], n) for (a, b), n in pairs.items() if n >= MIN_COUNT)
    first, second, counts = (np.array(column) for column in zip(*kept))
    np.savez_compressed(
        TABLE_PATH,
        syllables=np.array(syllables),
        totals=totals.astype(np.int32),
        starts=np.searchsorted(first, np.arange(len(syllables) + 1)).astype(np.int32),
        second=second.astype(np.uint16),
        level=np.round(np.log2(counts) * OUTPUT_STEPS).astype(np.uint8),
        words=np.array([(index[a], index[b]) for a, b in pairs_in_words(word_list)], np.uint16),
    )
    print(f"{len(kept)} pairs, {TABLE_PATH.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])

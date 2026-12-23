from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from vsf_core.vi_marks import Marks, count_marks, expected_marks, fits

_FONTS = (
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
FONTS = [f for f in _FONTS if Path(f).exists()]


def _line(text: str, font: str) -> np.ndarray:
    image = Image.new("RGB", (1200, 80))
    ImageDraw.Draw(image).text((30, 12), text, font=ImageFont.truetype(font, 40), fill="white")
    return np.asarray(image)


@pytest.mark.parametrize(
    ("word", "marks"),
    [("Ngươi", 1), ("Người", 1 + 1), ("Cưu", 0), ("Cứu", 1), ("đâu", 1), ("đầu", 2), ("bị", 1), ("chỉ", 1), ("đẹp", 0)],
)
def test_expected_marks(word: str, marks: int) -> None:
    # "ời" has the accent and the dot, "ươi" only the dot
    assert expected_marks(word) == marks


@pytest.mark.parametrize("font", FONTS)
@pytest.mark.parametrize(
    ("shown", "misread"),
    [
        ("Ngươi muốn chết sao?", "Người muốn chết sao?"),
        ("Người của tông môn đã đến", "Ngươi của tông môn đã đến"),
        ("Chuyện này bắt đâu từ đó", "Chuyện này bắt đầu từ đó"),
        ("Hung thủ chính là hắn", "Hùng thủ chính là hắn"),
    ],
)
def test_word_with_a_wrong_accent_does_not_fit(shown: str, misread: str, font: str) -> None:
    line = _line(shown, font)
    for right, wrong, marks in zip(shown.split(), misread.split(), count_marks(line, misread.split())):
        assert marks is not None
        assert fits(right, marks)
        assert fits(wrong, marks) == (right == wrong)


@pytest.mark.parametrize("font", FONTS)
def test_nothing_is_reported_when_the_other_words_do_not_fit(font: str) -> None:
    line = _line("Ngươi muốn chết sao?", font)
    assert count_marks(line, "Người môn chêt sào?".split())[0] is None


def test_empty_line_reports_nothing() -> None:
    assert count_marks(np.zeros((40, 300, 3), np.uint8), ["Ngươi", "muốn"]) == [None, None]


def test_merged_accents_count_as_two() -> None:
    assert fits("đầu", Marks(1, 1)) and fits("đâu", Marks(1, 1)) and not fits("đầu", Marks(1, 0))

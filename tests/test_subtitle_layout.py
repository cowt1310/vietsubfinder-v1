"""Tests for telling one or two letters of a subtitle from marks somewhere in the scene."""

from __future__ import annotations

from vsf_core.stable_reader import LineRead
from vsf_core.subtitle_layout import MIN_LINES, SubtitleLayout


def _line(text: str, box: tuple[int, int, int, int], confidence: float = 0.99) -> LineRead:
    return LineRead(text, confidence, box)


def _centred_film(lines: int = MIN_LINES) -> SubtitleLayout:
    layout = SubtitleLayout()
    for i in range(lines):
        half = 60 + 30 * (i % 12)
        assert layout.select([_line("Đi thôi nào", (860 - half, 190, 860 + half, 268))])
    return layout


def test_letters_elsewhere_in_the_scene_are_no_subtitle():
    layout = _centred_film()
    for box in ((102, 0, 219, 131), (808, 90, 826, 107), (949, 0, 1420, 322), (475, 200, 540, 270)):
        assert layout.select([_line("ở", box, 0.5)]) == []


def test_one_letter_line_at_the_place_of_the_subtitles_stays():
    layout = _centred_film()
    for text, box in (("Ừ", (830, 185, 890, 270)), ("ơ", (840, 215, 880, 262)), ("À!", (820, 192, 900, 266))):
        assert len(layout.select([_line(text, box, 0.5)])) == 1


def test_upper_row_of_two_line_subtitles_belongs_to_the_layout():
    layout = SubtitleLayout()
    for _ in range(MIN_LINES):
        layout.select([_line("Ta cũng đoán được", (571, 132, 1158, 201)), _line("là đại tiểu thư", (376, 192, 1350, 272))])
    assert layout.select([_line("Ừ", (830, 130, 890, 203), 0.5)])


def test_nothing_is_judged_before_enough_lines_are_known():
    assert _centred_film(MIN_LINES - 1).select([_line("ở", (102, 0, 219, 131), 0.5)])


def test_longer_text_is_always_kept_and_marks_teach_nothing():
    layout = _centred_film()
    assert layout.select([_line("Tập 5", (30, 5, 190, 60), 0.5)])
    for _ in range(500):
        layout.select([_line("ở", (102, 0, 219, 131), 0.5)])
    assert layout.select([_line("ở", (102, 0, 219, 131), 0.5)]) == []


def test_side_by_side_position_counts_only_when_subtitles_are_centred():
    layout = SubtitleLayout()
    for i in range(MIN_LINES):
        layout.select([_line("Đi thôi nào", (100, 190, 300 + 60 * (i % 12), 268))])  # left-aligned
    assert layout.select([_line("Ừ", (100, 190, 160, 268), 0.5)])


def test_short_answer_right_above_or_below_another_line_stays_even_if_no_line_stood_there_before():
    layout = _centred_film()
    long = _line("- Bọn họ cũng đừng hòng", (500, 190, 1220, 268))
    for box in ((815, 100, 905, 176), (500, 102, 590, 178), (830, 280, 890, 356)):  # same middle, same left side, below
        assert len(layout.select([_line("- Ừ", box, 0.7), long])) == 2
    for box in ((850, 150, 866, 170), (1300, 100, 1390, 176), (815, -90, 905, -14)):  # small, on the side, far up
        assert layout.select([_line("ở", box, 0.7), long]) == [long]

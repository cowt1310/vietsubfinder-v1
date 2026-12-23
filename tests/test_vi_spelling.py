"""Tests for choosing between spellings that the recognizer finds almost equally likely."""

from __future__ import annotations

import numpy as np
import pytest

from vsf_core.vi_context import log_prob
from vsf_core.vi_spelling import Speller, ctc_log_prob
from vsf_core.vi_syllables import LOG_FREQUENCY

CHARS = ["<blank>", " ", *"abcdeghiklmnopqrstuvxyđàáảãạâấầăắèéẹêếìíịòóôốồộơớờùúưứừụẳễẽỗệửểỉũCGHKMNTI.,!?"]


def _seen(
    text: str, doubts: dict[int, tuple[str, float]] | None = None, gaps: dict[int, float] | None = None
) -> np.ndarray:
    """
    Recognizer output for `text`; doubts: position -> (other letter, its probability),
    gaps: position -> probability of a space after that letter.
    """
    rows = []
    for i, char in enumerate(text):
        p = np.full(len(CHARS), 1e-6)
        other, share = (doubts or {}).get(i, ("", 0.0))
        p[CHARS.index(char)] = 1.0 - share
        if other:
            p[CHARS.index(other)] = share
        blank = np.full(len(CHARS), 1e-6)
        blank[0] = 1.0 - (gaps or {}).get(i, 0.0)
        blank[1] = max(1e-6, (gaps or {}).get(i, 0.0))
        rows += [p, blank]
    probs = np.array(rows)
    return np.log(probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def speller() -> Speller:
    return Speller(CHARS)


def test_ctc_probability_sums_over_all_alignments():
    # Two time steps, letters a and blank equally likely: "a" is a+blank, blank+a, a+a
    lp = np.log(np.array([[0.5, 0.0, 0.5], [0.5, 0.0, 0.5]]) + 1e-12)
    assert ctc_log_prob(lp, [2]) == pytest.approx(np.log(0.75), abs=1e-6)
    # "aa" needs a blank in between, which two steps cannot hold
    assert ctc_log_prob(lp, [2, 2]) < -20


def test_syllable_that_does_not_exist_gives_way_to_a_near_equal_real_one(speller):
    runs = [("cô khộng nói", _seen("cô khộng nói", {5: ("ô", 0.3)}))]
    assert speller.respell("cô khộng nói", runs) == "cô không nói"


def test_wrong_first_letter_of_an_impossible_syllable_is_corrected(speller):
    runs = [("Ghắc là có", _seen("Ghắc là có", {0: ("C", 0.4)}))]
    assert speller.respell("Ghắc là có", runs) == "Chắc là có"


def test_clearly_visible_spelling_stays_even_when_rare(speller):
    runs = [("nguôi hận", _seen("nguôi hận".replace("ậ", "ạ"), {}))]
    assert speller.respell("nguôi hạn", runs) == "nguôi hạn"
    runs = [("Tom khộng", _seen("Tom khộng", {5: ("ô", 0.00001)}))]
    assert speller.respell("Tom khộng", runs) == "Tom khộng"


def test_punctuation_capitals_and_unreadable_runs_are_kept(speller):
    text = "Thật sáo?!".replace("ậ", "ạ")
    runs = [(text, _seen(text, {6: ("a", 0.45)})), ("bcd", _seen("bcd"))]
    assert speller.respell(text, runs) == text.replace("sáo", "sao")
    assert speller.respell("Tên lạ", []) == "Tên lạ"


def test_capital_i_in_front_of_a_word_may_be_a_small_l(speller):
    text = "Mau Iên".replace("M", "C")
    assert speller.respell(text, [(text, _seen(text, {4: ("l", 0.3)}))]) == "Cau lên"


@pytest.mark.parametrize(
    "read, position, other, share, expected",
    [
        ("cô đãng nhớ ai", 4, "a", 0.01, "cô đang nhớ ai"),
        ("Chẳng lê...", 7, "ẽ", 0.05, "Chẳng lẽ..."),
        ("đệ tử ngoại mỗn", 13, "ô", 0.02, "đệ tử ngoại môn"),
        ("sao cô lai đi", 8, "ạ", 0.01, "sao cô lại đi"),
    ],
)
def test_neighbouring_words_decide_what_the_picture_leaves_open(speller, read, position, other, share, expected):
    assert speller.respell(read, [(read, _seen(read, {position: (other, share)}))]) == expected


def test_missing_spaces_are_put_back_where_the_picture_hints_at_them(speller):
    glued = "cònđã bịngườitaức hiếp".replace("ế", "ê")
    gaps = {2: 0.02, 7: 0.1, 12: 0.05, 14: 0.3}
    assert speller.respell(glued, [(glued, _seen(glued, gaps=gaps))]) == "còn đã bị người ta ức hiêp"


def test_word_without_a_gap_or_with_impossible_parts_is_not_split(speller):
    assert speller.respell("Kitô nói", [("Kitô nói", _seen("Kitô nói"))]) == "Kitô nói"
    # "tr" alone is no syllable
    assert " " not in speller.respell("trồiạ", [("trồiạ", _seen("trồiạ", gaps={1: 0.3}))])


def test_readings_that_split_the_line_differently_do_not_disturb(speller):
    runs = [("cònđã đi", _seen("cònđã đi", gaps={2: 0.05})), ("còn đã đi", _seen("còn đã đi"))]
    assert speller.respell("cònđã đi", runs) == "còn đã đi"


def test_names_are_not_bent_to_the_more_usual_word(speller):
    text = "Tiểu Hôi"
    assert speller.respell(text, [(text, _seen(text, {6: ("ồ", 0.2)}))]) == text


def test_context_probabilities_prefer_real_word_pairs_and_fall_back_to_the_syllable():
    assert log_prob("chẳng", "lẽ") - log_prob("chẳng", "lê") > 3
    assert log_prob("cô", "đang") - log_prob("cô", "đãng") > 5
    assert log_prob("xyz", "không") == pytest.approx(np.log(10**-2.1), abs=1e-6)  # nothing known before it
    assert log_prob("cô", "khộng") < log_prob("cô", "không") - 8
    following = sum(np.exp(log_prob("cô", s)) for s in LOG_FREQUENCY)
    assert 0.5 < following <= 1.1


def test_dictionary_words_count_even_where_wikipedia_has_no_example():
    """Wikipedia seldom talks like people do: "chó má", "tính sổ", "cưỡi hổ"."""
    assert log_prob("chó", "má") > log_prob("chó", "mà")
    assert log_prob("tính", "sổ") > log_prob("tính", "số")
    assert log_prob("cưỡi", "hổ") > log_prob("cưỡi", "hồ")


def test_more_usual_word_does_not_overrule_a_clear_picture(speller):
    assert speller.respell("ông đâu", [("ông đâu", _seen("ông đâu", {5: ("ầ", 0.03)}))]) == "ông đâu"


def _picture(text: str, marks: list[tuple[int, int]]) -> np.ndarray:
    """Every letter is a bar; marks: (position in the text, how many dots above that letter)."""
    line = np.zeros((60, 24 * len(text) + 20, 3), np.uint8)
    for i, char in enumerate(text):
        if char != " ":
            line[25:50, 12 + 20 * i : 20 + 20 * i] = 255
    for i, count in marks:
        for k in range(count):
            line[14 - 8 * k : 19 - 8 * k, 13 + 20 * i : 19 + 20 * i] = 255
    return line


def test_marks_in_the_picture_overrule_a_reading_that_seems_certain(speller):
    text = "Người có hiểu không"
    runs = [(text, _seen(text, {3: ("ơ", 0.005)}))]
    others = [(7, 1), (10, 1), (11, 2), (16, 1)]
    assert speller.respell(text, runs) == text
    assert speller.respell(text, runs, _picture(text, [(3, 1), (4, 1), *others])) == text
    assert speller.respell(text, runs, _picture(text, [(4, 1), *others])) == "Ngươi có hiểu không"


def test_marks_cannot_bring_in_a_spelling_the_recognizer_does_not_see_at_all(speller):
    text = "Người có hiểu không"
    others = [(7, 1), (10, 1), (11, 2), (16, 1)]
    assert speller.respell(text, [(text, _seen(text))], _picture(text, [(4, 1), *others])) == text


def test_multilingual_reading_decides_between_accents_that_it_knows(speller):
    text = "năm nào cũng chính chiến"
    runs = [(text, _seen(text, {15: ("i", 0.15)}))]
    assert speller.respell(text, runs) == text
    assert speller.respell(text, runs, other="năm nào cũng chinh chin") == "năm nào cũng chinh chiến"
    assert speller.respell(text, runs, other="năm nào cũng") == text  # nobody knows which word is which


def test_one_blurred_reading_of_many_does_not_change_a_word(speller):
    text = "Thảo Mộc Chi Công"
    blurred = "Thảo Mộc Chỉ Công"
    runs = [(text, _seen(text, {11: ("ỉ", 0.2)}))] * 4 + [(blurred, _seen(blurred))]
    assert speller.respell(text, runs) == text

"""Tests for choosing between spellings that the recognizer finds almost equally likely."""

from __future__ import annotations

import numpy as np
import pytest

from vsf_core.vi_spelling import Speller, ctc_log_prob

CHARS = ["<blank>", " ", *"abcdeghiklmnopqrstuvxyđàáảãạâấầăắèéẹêếìíịòóôốồộơớờùúưứừụCGNTI.,!?"]


def _seen(text: str, doubts: dict[int, tuple[str, float]] | None = None) -> np.ndarray:
    """Recognizer output for `text`; doubts: position -> (other letter, its probability)."""
    rows = []
    for i, char in enumerate(text):
        p = np.full(len(CHARS), 1e-6)
        other, share = (doubts or {}).get(i, ("", 0.0))
        p[CHARS.index(char)] = 1.0 - share
        if other:
            p[CHARS.index(other)] = share
        blank = np.full(len(CHARS), 1e-6)
        blank[0] = 1.0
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
    runs = [("Tom khộng", _seen("Tom khộng", {5: ("ô", 0.001)}))]
    assert speller.respell("Tom khộng", runs) == "Tom khộng"


def test_punctuation_capitals_and_unreadable_runs_are_kept(speller):
    text = "Thật sáo?!".replace("ậ", "ạ")
    runs = [(text, _seen(text, {6: ("a", 0.45)})), ("bcd", _seen("bcd"))]
    assert speller.respell(text, runs) == text.replace("sáo", "sao")
    assert speller.respell("Tên lạ", []) == "Tên lạ"


def test_capital_i_in_front_of_a_word_may_be_a_small_l(speller):
    text = "Mau Iên".replace("M", "C")
    assert speller.respell(text, [(text, _seen(text, {4: ("l", 0.3)}))]) == "Cau lên"

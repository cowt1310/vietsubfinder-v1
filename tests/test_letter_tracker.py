"""Subtitles found by their outlined letters."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from vsf_core.letter_tracker import LetterTracker

W, H = 1152, 200
FRAME_MS = 40


def _frame(texts, background) -> np.ndarray:
    frame = np.empty((H, W, 3), np.uint8)
    frame[:] = background
    for text, x_middle, baseline in texts:
        (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 4)
        letters = np.zeros((H, W), np.uint8)
        cv2.putText(letters, text, (x_middle - width // 2, baseline), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 4)
        frame[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = (90, 10, 10)
        frame[letters > 127] = 255
    return frame


def _track_any(cues, frames: int, background=lambda i: (60, 60, 60)):
    """cues: (first, last_exclusive, text, middle, baseline). Returns every subtitle found."""
    tracker = LetterTracker(544, 1.0)
    for i in range(frames):
        shown = [cue[2:] for cue in cues if cue[0] <= i < cue[1]]
        tracker.add(i * FRAME_MS, _frame(shown, background(i)))
    tracker.finish(frames * FRAME_MS)
    return tracker.take()


def _track(cues, frames: int, background=lambda i: (60, 60, 60)):
    found = _track_any(cues, frames, background)
    for text in found:  # every letter has to be lit in the darkest picture, else a frame without the text is in it
        assert np.median(text.darkest.max(axis=2)[text.letters > 0]) > 200
        assert np.median(text.raw.max(axis=2)[text.letters > 0]) > 200
    return found


def _spans(texts):
    return [(t.first, t.end) for t in texts]


def test_two_lines_one_after_the_other_have_exact_bounds():
    found = _track([(10, 31, "Where are you", 576, 150), (31, 39, "Here", 576, 150)], 60)
    assert _spans(found) == [(10, 31), (31, 39)]
    assert found[0].end_ms == found[1].start_ms == 31 * FRAME_MS


def test_same_line_with_a_short_gap_is_two_subtitles():
    for phase in range(4):
        a, b = 10 + phase, 30 + phase
        found = _track([(a, b, "Uncle", 576, 150), (b + 1, b + 20, "Uncle", 576, 150)], 70)
        assert _spans(found) == [(a, b), (b + 1, b + 20)]


def test_line_on_a_red_scene_does_not_continue_the_one_before_it():
    """Red is as bright as white in its strongest channel."""
    red = lambda i: (60, 60, 60) if i < 30 else (50, 40, 240)
    found = _track([(5, 30, "Many years passed", 576, 150), (34, 55, "Feeding the enemy", 576, 150)], 70, red)
    assert _spans(found) == [(5, 30), (34, 55)]


@pytest.mark.parametrize("change", range(30, 34))
@pytest.mark.parametrize("dark, bright", [(60, 170), (110, 170)])
def test_line_replaced_on_a_bright_scene_is_not_taken_for_the_first_one(change, dark, bright):
    """The scene and the new letters light up most of the places where the old letters stood."""
    planks = np.empty((H, W, 3), np.uint8)
    planks[:] = np.where(np.arange(W) % 24 < 14, bright, dark)[None, :, None]
    cues = [(10, change, "Where are you", 576, 150), (change, 55, "When are they", 576, 150)]
    assert _spans(_track(cues, 70, lambda i: planks)) == [(10, change), (change, 55)]


@pytest.mark.parametrize("change", range(30, 34))
@pytest.mark.parametrize(
    "first, second", [("Where", "Hem"), ("Never", "Men"), ("Boss", "Noon"), ("Soon", "Bone"), ("Boss", "Been")]
)
def test_line_whose_strokes_nearly_stand_on_those_of_the_one_before_it_is_a_new_one(change, first, second):
    cues = [(10, change, first, 576, 150), (change, 55, second, 576, 150)]
    assert _spans(_track(cues, 70)) == [(10, change), (change, 55)]


@pytest.mark.parametrize("change", range(30, 34))
@pytest.mark.parametrize("first, second", [("He", "From the house"), ("Here", "Where are you")])
def test_short_line_below_a_long_sign_is_not_taken_for_the_next_one(change, first, second):
    """What joins it is little beside all the letters of the sign, but much beside its own."""
    cues = [
        (5, 65, "Copyright of this film and its music", 576, 50),
        (10, change, first, 576, 150),
        (change, 55, second, 576, 150),
    ]
    spans = _spans(_track(cues, 70))
    assert (change, 55) in spans
    assert any(end == change and begin <= 10 for begin, end in spans)


def test_text_that_changes_below_a_sign_that_stays_is_noticed():
    sign = (0, 80, "Visit our home page for more", 576, 60)
    found = _track([sign, (20, 40, "Yes", 576, 150), (50, 62, "No", 576, 150)], 80)
    assert _spans(found) == [(0, 20), (20, 40), (40, 50), (50, 62), (62, 80)]


@pytest.mark.parametrize("lead", [1, 3, 5, 6, 8, 12])
@pytest.mark.parametrize("glint", [("HH", 800, 150), ("HH", 520, 60)])
def test_glint_of_the_scene_before_the_text_does_not_spoil_it(lead, glint):
    """A bright piece of armour that passes for a letter, in the row of the text or above it."""
    text = (20, 45, "The upper house", 576, 150)
    found = _track([(20 - lead, 45, *glint), text], 60)
    shown = [t for t in found if t.end == 45]
    assert len(shown) == 1
    width = np.ptp(np.flatnonzero((shown[0].letters > 0).any(axis=0)))
    assert width > 250  # the whole line
    assert 20 - min(lead, 7) <= shown[0].first <= 20


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("lead", [6, 9, 12])
def test_glint_that_ends_after_the_text_has_begun_takes_no_frames_from_it(phase, lead):
    """Else too few of them are left of a line that is only on screen for a moment."""
    begin = 20 + phase
    found = _track([(begin - lead, begin + 3, "HH", 800, 60), (begin, begin + 9, "The upper house", 576, 150)], 50)
    assert _spans(found)[-1] == (begin, begin + 9)
    assert all(t.end <= begin for t in found[:-1])


@pytest.mark.parametrize("phase", range(4))
def test_glints_that_come_and_go_beside_a_line_do_not_cut_it(phase):
    line = (10, 50, "The upper house", 576, 150)
    glints = [(10, 26 + phase, "HH", 760, 60), (25 + phase, 38, "HH", 380, 60)]
    assert _spans(_track([line, *glints], 60)) == [(10, 50)]


@pytest.mark.parametrize("phase", range(4))
def test_glint_that_comes_later_than_the_text_does_not_delay_it(phase):
    begin = 20 + phase
    glints = [(begin - 9, begin + 4, "HH", 760, 60), (begin + 3, begin + 30, "HH", 380, 60)]
    found = _track([*glints, (begin, begin + 30, "The upper house", 576, 150)], 60)
    assert (begin, begin + 30) in _spans(found)


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("left", [3, 4, 5, 6])
def test_glint_that_ends_shortly_before_a_short_line_does_not_take_it_along(phase, left):
    begin = 20 + phase
    cues = [(begin - 3, begin + left, "iii", 576, 50), (begin, begin + 9, "The upper house", 576, 150)]
    assert any(first <= begin + 1 and end == begin + 9 for first, end in _spans(_track(cues, 50)))


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("lead", [2, 5, 9])
@pytest.mark.parametrize("x", [430, 800])
def test_short_line_beside_a_glint_that_was_there_before_is_noticed(phase, lead, x):
    """As a rule a word does not join a row, but this row was not in the middle."""
    begin = 20 + phase
    cues = [(begin - lead, begin + 7, "HHH", x, 150), (begin, begin + 9, "Ta", 576, 150)]
    ta = [t for t in _track(cues, 50) if t.first >= begin - 7 and t.raw[120:155, 555:600].max() > 200]
    assert ta and ta[0].letters[120:155, 555:600].any()


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("lead", [5, 7, 9])
def test_glint_of_the_size_of_a_word_takes_no_frames_from_a_short_line(phase, lead):
    begin = 20 + phase
    found = _track([(begin - lead, begin + 2, "HH", 800, 60), (begin, begin + 8, "Here", 576, 150)], 50)
    assert (begin, begin + 8) in _spans(found)


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("lead", [0, 3, 9])
def test_glint_that_outlives_a_short_line_takes_no_frames_from_it(phase, lead):
    begin = 20 + phase
    found = _track([(begin - lead, begin + 30, "HH", 800, 60), (begin, begin + 9, "Here", 576, 150)], 60)
    assert any(t.end == begin + 9 and t.first <= begin and t.letters[120:155, 540:620].any() for t in found)


@pytest.mark.parametrize("phase", range(4))
def test_line_on_a_scene_with_pure_red_pieces_beside_it_is_noticed(phase):
    """Red letters or pieces of a scene are bright in one channel and as dark as an outline in luminance."""
    scene = np.full((H, W, 3), 25, np.uint8)
    for x in range(280, 440, 40):
        scene[115:150, x : x + 12] = (0, 0, 255)
    begin = 20 + phase
    found = _track_any([(begin, begin + 12, "Where are you", 576, 150)], 50, lambda i: scene)
    assert any(t.first <= begin and t.end == begin + 12 and t.letters[115:155, 480:680].any() for t in found)


@pytest.mark.parametrize("phase", range(4))
def test_small_glint_after_a_short_line_beside_a_glint_takes_no_frames_from_it(phase):
    begin = 20 + phase
    cues = [
        (begin, begin + 12, "HH", 800, 60),
        (begin, begin + 8, "Here", 576, 150),
        (begin, begin + 8, "HHH", 800, 150),
        (begin + 5, begin + 20, "l l", 576, 95),
    ]
    assert any(t.end == begin + 8 and t.first <= begin + 1 for t in _track(cues, 60))


@pytest.mark.parametrize("phase", range(4))
def test_line_beside_a_glint_keeps_some_frames_when_a_sign_fades_in_over_it(phase):
    begin = 20 + phase
    tracker = LetterTracker(544, 1.0)
    for i in range(80):
        shown = [("Here", 576, 150), ("HH", 664, 150)] if begin <= i < begin + 9 else []
        frame = _frame(shown + [("Copyright of this film", 576, 60)] * (i >= begin + 5), (60, 60, 60))
        if i < begin + 9:
            frame[:90][(frame[:90] == (90, 10, 10)).all(axis=2)] = 110  # its outline comes last
        tracker.add(i * FRAME_MS, frame)
    tracker.finish(80 * FRAME_MS)
    assert any(t.first <= begin < t.end and t.letters[120:155, 540:620].any() for t in tracker.take())


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("later", [2, 3, 4])
def test_glint_in_the_middle_that_comes_later_takes_no_frames_from_a_short_line(phase, later):
    begin = 20 + phase
    cues = [(begin, begin + 8, "Here", 576, 150), (begin + later, begin + 30, "l l", 576, 60)]
    assert any(t.first <= begin and t.end >= begin + 8 for t in _track(cues, 60))


@pytest.mark.parametrize("letter", ["E", "F"])
def test_line_of_a_single_narrow_letter_is_found_in_the_middle_only(letter):
    assert _spans(_track([(20, 40, letter, 576, 150)], 60)) == [(20, 40)]
    assert _spans(_track([(20, 40, letter, 640, 150)], 60)) == []


def test_sign_that_never_leaves_is_let_go():
    found = _track([(0, 480, "Company", 576, 60), (440, 460, "Hello there", 576, 150)], 480)
    assert found[0].end_ms <= 16_000
    assert (440, 460) in _spans(found)


def test_scene_without_outlined_letters_gives_nothing():
    rng = np.random.default_rng(3)
    noise = cv2.resize(rng.integers(0, 255, (25, 144, 3), np.uint8), (2 * W, H), interpolation=cv2.INTER_CUBIC)
    tracker = LetterTracker(544, 1.0)
    for i in range(60):
        tracker.add(i * FRAME_MS, noise[:, 6 * i : 6 * i + W].copy())
    tracker.finish(60 * FRAME_MS)
    assert tracker.take() == []

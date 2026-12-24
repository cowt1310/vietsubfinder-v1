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


def _track_any(cues, frames: int, background=lambda i: (60, 60, 60), above: int = 0):
    """cues: (first, last_exclusive, text, middle, baseline). Returns every subtitle found."""
    tracker = LetterTracker(544, 1.0, above)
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


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("before", [None, "Many years passed"])
def test_line_on_a_scene_of_pure_red_begins_when_it_is_there(phase, before):
    """Such a scene is as bright as letters in its strongest channel and as dark as their outline in luminance."""
    red = lambda i: (0, 0, 240)
    cues = [(20 + phase, 45 + phase, "Where are you", 576, 150)]
    if before:
        cues = [(5, 20 + phase, before, 576, 100), (20 + phase, 45 + phase, "Where are you", 576, 150)]
    assert _spans(_track(cues, 60, red)) == [cue[:2] for cue in cues]


@pytest.mark.parametrize("phase", range(4))
def test_line_that_joins_another_on_a_scene_of_pure_red_begins_when_it_is_there(phase):
    joins = 26 + phase
    cues = [(10, 50, "Where are you", 576, 150), (joins, 50, "Behind the old palace", 576, 100)]
    found = _track(cues, 60, lambda i: (0, 0, 240))
    assert _spans(found) == [(10, joins), (joins, 50)]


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
@pytest.mark.parametrize("lead", range(2, 8))
def test_line_that_comes_when_a_glint_goes_does_not_begin_with_the_glints(phase, lead):
    begin = 20 + phase
    cues = [(3, 60, "HH", 800, 60), (begin - lead, begin + 1, "HI", 500, 90), (begin, 45, "Where is he", 576, 150)]
    (text,) = [t for t in _track_any(cues, 75) if np.count_nonzero(t.letters) > 1500]
    assert text.first == begin
    assert np.count_nonzero(text.darkest.max(axis=2) > 200) > 1500  # it is in every frame


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("lead", range(3, 7))
def test_line_that_comes_while_a_glint_fades_does_not_begin_with_the_glints(phase, lead):
    begin = 20 + phase

    def background(i):
        scene = np.full((H, W, 3), 60, np.uint8)
        if begin - lead <= i <= begin:
            scene[50:110, 440:540] = 10
            colour = (255, 255, 255) if i < begin else (200, 70, 70)
            cv2.putText(scene, "HI", (460, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 4)
        return scene

    cues = [(3, 60, "HH", 800, 60), (begin, 45, "Where is he", 576, 150)]
    (text,) = [t for t in _track_any(cues, 75, background) if np.count_nonzero(t.letters) > 1500]
    assert text.first == begin
    assert np.count_nonzero(text.darkest.max(axis=2) > 200) > 1500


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


ABOVE = 70  # rows of the picture that lie above the region; a line of text is about 30 high
LOWER = (576, 125)
UPPER = (576, 65)


@pytest.mark.parametrize("phase", range(4))
def test_line_that_appears_above_the_region_over_a_line_that_stays_starts_a_new_subtitle(phase):
    """The region fits one line, and the second speaker's line comes later and stands above it."""
    joins = 28 + phase
    cues = [(10, 60, "They will not get away either", *LOWER), (joins, 60, "Nearly at the second step", *UPPER)]
    found = _track_any(cues, 75, above=ABOVE)
    assert _spans(found) == [(10, joins), (joins, 60)]
    upper = found[1].darkest[:ABOVE].max(axis=2)
    assert np.count_nonzero(upper > 200) > 1000  # it is in every frame of its subtitle


@pytest.mark.parametrize("phase", range(4))
def test_line_above_the_region_that_leaves_first_ends_the_subtitle(phase):
    leaves = 28 + phase
    cues = [(10, 60, "They will not get away either", *LOWER), (10, leaves, "Nearly at the second step", *UPPER)]
    assert _spans(_track_any(cues, 75, above=ABOVE)) == [(10, leaves), (leaves, 60)]


@pytest.mark.parametrize("phase", range(4))
def test_short_answer_at_the_left_side_of_a_long_line_is_a_line_too(phase):
    """Not every subtitle is centred line by line: the two lines of a dialogue can begin on the same column."""
    long, answer = ("- They will not get away either", 576, 170), ("- Yes", 368, 120)
    change = 28 + phase
    assert _spans(_track_any([(10, 60, *long), (change, 60, *answer)], 75)) == [(10, change), (change, 60)]
    assert _spans(_track_any([(10, 60, *long), (10, change, *answer)], 75)) == [(10, change), (change, 60)]


def test_line_above_the_region_may_stand_as_far_up_as_wide_line_spacing_puts_it():
    """No tall letters in the lower line: twice its height from line to line and a bit more."""
    cues = [(10, 60, "- some more, no rush", 576, 135), (28, 60, "- Now", 576, 75)]
    assert _spans(_track_any(cues, 75, above=ABOVE)) == [(10, 28), (28, 60)]


@pytest.mark.parametrize("sign", [("Sect of the azure cloud", 250, 65), ("Palace of ice", 576, 30)])
def test_sign_above_the_region_that_is_no_line_of_the_subtitle_does_not_cut_it(sign):
    """One stands to the left, the other too far up."""
    cues = [(10, 60, "Where are you", 576, 170), (28, 45, *sign)]
    assert _spans(_track_any(cues, 75, above=ABOVE)) == [(10, 60)]


@pytest.mark.parametrize("phase", range(4))
def test_ornament_in_the_middle_that_reaches_into_the_region_does_not_cut_a_line(phase):
    """The gold of a throne just above the subtitle: some bright strokes, far from as many as in a line of text."""
    throne = np.full((H, W, 3), 60, np.uint8)
    points = [(505, 54), (553, 89), (599, 89), (647, 54)]
    cv2.polylines(throne, [np.array(points)], False, (200, 240, 255), 2)

    def background(i):
        return throne if 24 + phase <= i < 37 + phase else (60, 60, 60)

    last = 40 + phase
    cues = [(10, last, "They are all here by now", 576, 140)]
    assert _spans(_track_any(cues, 60, background, ABOVE)) == [(10, last)]


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("early", [1, 3, 5, 7])
def test_glint_that_leaves_just_before_a_line_takes_no_frames_from_it(phase, early):
    last = 40 + phase
    cues = [(10, last, "They are all here by now", 576, 150), (20, last - early, "HH", 850, 60), (25, 60, "HH", 300, 60)]
    assert _spans(_track_any(cues, 75))[0] == (10, last)


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("early", range(1, 6))
def test_glint_that_leaves_just_before_the_next_line_does_not_mix_the_two(phase, early):
    """A block of frames that reaches into the next line shows only the strokes that both have in common."""
    change = 40 + phase
    cues = [
        (10, change, "They will all be here by now", 576, 150),
        (change, 65, "They call the old man", 576, 150),
        (10, change - early, "HH", 300, 60),
        (10, 65, "HWHWH", 820, 60),
    ]
    found = _track(cues, 80)
    assert _spans(found) == [(10, change), (change, 65)]
    assert all(np.count_nonzero(text.letters) > 3000 for text in found)


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("early", [1, 3, 6])
def test_line_whose_neighbour_leaves_just_before_it_keeps_its_last_frames(phase, early):
    last = 40 + phase
    cues = [(10, last, "They are all here by now", 576, 150), (10, last - early, "Yes", 576, 100)]
    assert _spans(_track_any(cues, 60)) == [(10, last)]


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("late", [1, 3, 6])
@pytest.mark.parametrize("glint", [("HWHWH", 800, 60), ("HWH", 576, 60)])
@pytest.mark.parametrize("after", [[], ["Over there"]])
def test_glint_that_stays_a_little_longer_does_not_lengthen_a_line(phase, late, glint, after):
    change = 40 + phase
    cues = [(10, change, "Where is he", 576, 150), (10, change + late, *glint)]
    cues += [(change, 65, text, 576, 150) for text in after]
    assert _spans(_track_any(cues, 80))[0] == (10, change)


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("early", [1, 3, 6])
def test_line_whose_neighbour_changes_just_before_it_leaves_takes_no_frames_from_the_next(phase, early):
    last = 40 + phase
    cues = [(10, last, "They are all here", 576, 150), (10, last - early, "Yes", 576, 100), (last - early, 60, "Go", 576, 100)]
    found = _spans(_track_any(cues, 75))
    assert found[0] == (10, last - early) and found[-1][1] == 60 and found[1][0] <= last


@pytest.mark.parametrize("phase", range(4))
def test_subtitle_ends_when_nothing_of_it_is_left_in_the_region(phase):
    last = 40 + phase
    cues = [(10, last, "They will not", *LOWER), (10, 60, "Nearly at the second step", *UPPER), (last, 60, "HH", *LOWER)]
    assert all(text.letters.any() for text in _track_any(cues, 75, above=ABOVE))


def test_text_above_the_region_alone_is_no_subtitle():
    assert _track_any([(10, 60, "Palace of ice", *UPPER)], 75, above=ABOVE) == []


def test_line_above_the_region_that_stays_alone_does_not_go_on():
    """The lower line was there for too few frames to be a subtitle of its own."""
    cues = [(10, 14, "They will not get away either", *LOWER), (10, 60, "Nearly at the second step, my lord", *UPPER)]
    assert all(end <= 20 for _, end in _spans(_track_any(cues, 75, above=ABOVE)))


def test_letters_are_marked_in_the_region_only():
    cues = [(10, 60, "They will not get away either", *LOWER), (10, 60, "Nearly at the second step", *UPPER)]
    (text,) = _track_any(cues, 75, above=ABOVE)
    assert text.letters.shape == (H - ABOVE, W)
    rows = np.flatnonzero(text.letters.any(axis=1))
    assert 15 <= rows[0] and rows[-1] <= LOWER[1] - ABOVE + 15
    assert text.letters_above.shape == (ABOVE, W) and np.count_nonzero(text.letters_above) > 1000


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


def test_a_line_that_stays_is_seen_until_a_short_piece_with_glints_begins():
    """The glints do not all come with the same frame, and none of them is there in the one before."""
    glints = [(26, 34, "MMMM MMMM MMMM", 576, 90), (27, 34, "v", 576, 30)]
    for phase in range(4):
        cues = [(a + phase, b + phase, *what) for a, b, *what in [(10, 60, "I have no time for this", 576, 150), *glints]]
        first, second, third = _track_any(cues, 80)
        assert first.seen_until_ms >= second.start_ms and second.seen_until_ms >= third.start_ms


def _rim_of(rows: slice, picture: np.ndarray) -> int:
    """How many pixels of a dark outline the picture has there."""
    return np.count_nonzero(picture[rows, :, 1] < 30)


@pytest.mark.parametrize("phase", range(4))
def test_picture_of_a_line_has_nothing_of_a_line_that_joins_it(phase):
    """The reader would see the rim of the new letters in the frames that belong to the next subtitle."""
    joins = 28 + phase
    found = _track_any([(10, 60, "I will go", 576, 150), (joins, 60, "And so will I", 576, 60)], 75)
    assert _spans(found) == [(10, joins), (joins, 60)]
    assert _rim_of(slice(0, 80), found[0].darkest) == 0
    assert _rim_of(slice(110, 170), found[0].darkest) > 1000


@pytest.mark.parametrize("phase", range(4))
@pytest.mark.parametrize("lead", [9, 12, 30])
def test_picture_of_a_glint_has_nothing_of_the_line_that_comes_after_it(phase, lead):
    begin = 40 + phase
    found = _track_any([(begin - lead, begin + 3, "HH", 800, 60), (begin, begin + 20, "The upper house", 576, 150)], 80)
    assert _spans(found)[-1] == (begin, begin + 20)
    assert len(found) == 2 and _rim_of(slice(110, 170), found[0].darkest) == 0

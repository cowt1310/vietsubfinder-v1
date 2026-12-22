"""Decisions of the reader that combines AsterNet with the multilingual recognizer."""

import warnings

import cv2
import numpy as np

from vsf_core.stable_reader import (
    DOUBTFUL_CONFIDENCE,
    FAINT_CONFIDENCE,
    LineRead,
    StableCueReader,
    agreement,
    clean_line,
    decide_line,
    is_foreign_line,
    is_overlay,
    join_lines,
    keep_bright,
    merge_lines,
    reconcile,
    remove_border_background,
    trim_sides,
)
from vsf_core.vi_recognizer import prepare_hardsub_line_rgb


def test_chinese_line_is_left_out_even_with_a_latin_watermark_behind_it():
    assert is_foreign_line(LineRead("我们去吧", 1.0))
    assert is_foreign_line(LineRead("Website duy nhat你听好了tai SITE.COM", 0.9))
    assert not is_foreign_line(LineRead("Chúng ta đi nào", 0.99))
    assert not is_foreign_line(LineRead("一", 0.3))
    assert decide_line([LineRead("H11]ZPB", 0.95)], LineRead("我们去吧", 1.0), 0.45) is None


def test_reading_confirmed_by_the_other_recognizer_wins_over_a_garbled_one():
    line = decide_line(
        [LineRead("COg O ANO CH LASEW", 0.97), LineRead("Chúng ta cùng rời khỏi đây", 0.9)],
        LineRead("Chúng ta cung ri khi đây", 0.92),
        0.45,
    )
    assert line.text == "Chúng ta cùng rời khỏi đây"
    assert line.confidence > 0.72


def test_line_that_only_one_recognizer_can_read_is_kept_for_review():
    only_vietnamese = decide_line([LineRead("Đừng bỏ ta lại", 0.97)], LineRead("", 0.0), 0.45)
    only_other = decide_line([LineRead("x7/", 0.3)], LineRead("Dng b ta li", 0.95), 0.45)
    assert (only_vietnamese.text, only_vietnamese.confidence) == ("Đừng bỏ ta lại", DOUBTFUL_CONFIDENCE)
    assert (only_other.text, only_other.confidence) == ("Dng b ta li", DOUBTFUL_CONFIDENCE)


def test_line_only_the_multilingual_recognizer_sees_is_kept_for_review():
    assert decide_line([LineRead("", 0.0)], LineRead("Vâng a", 0.92), 0.45) == LineRead("Vâng a", DOUBTFUL_CONFIDENCE)


def test_picture_noise_is_dropped():
    assert decide_line([LineRead("5 MM]", 0.45), LineRead("", 0.0)], LineRead("", 0.0), 0.45) is None


def test_missing_tone_mark_and_punctuation_come_from_the_second_reading():
    assert reconcile("Ta đưa người về nhà", "Ta đưa ngươi v nhà") == "Ta đưa ngươi về nhà"
    assert reconcile("Khiến người ta thương:", "Khin ngưi ta thương") == "Khiến người ta thương"
    assert reconcile('Tránh ra, đừng cản "ta!', "Tránh ra, đng cn ta!") == "Tránh ra, đừng cản ta!"
    assert reconcile("Ta..", "Ta...") == "Ta..."


def test_agreement_ignores_accents():
    assert agreement("Đúng là lấy trứng chọi đá", "Đúng là ly trng chi đá") > 0.85
    assert agreement("Giữa trời", "xj4 7PN") < 0.4


def test_bright_scene_behind_outlined_text_becomes_black_and_letters_stay():
    image = np.full((60, 300, 3), 235, np.uint8)
    letters = np.zeros((60, 300), np.uint8)
    cv2.putText(letters, "HELLO", (40, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3)
    image[cv2.dilate(letters, np.ones((9, 9), np.uint8)) > 0] = (90, 20, 10)
    image[letters > 0] = 255
    cleaned = remove_border_background(image)
    assert cleaned[5, 5].max() == 0 and cleaned[55, 290].max() == 0
    assert (cleaned[letters > 0].min(axis=1) == 255).mean() > 0.99


def test_faint_watermark_is_dropped_but_a_dim_line_both_can_read_stays():
    watermark = LineRead("Website duy nhat, nhanh nhat tai SITE", 0.99)
    assert decide_line([LineRead("ab c", 0.2)], watermark, 0.45, faint=True) is None
    assert decide_line([LineRead("Chờ ta với", 0.9)], LineRead("Ch ta vi", 0.9), 0.45, faint=True).text == "Chờ ta với"


def test_spelling_seen_by_most_readings_wins():
    readings = [LineRead("Vận sư huynh", 0.99), LineRead("Vạn sư huynh", 0.98), LineRead("Vạn sư huynh", 0.97)]
    assert decide_line(readings, LineRead("Vn sư huynh", 0.97), 0.45).text == "Vạn sư huynh"


def test_reading_with_words_that_exist_wins_over_a_surer_one():
    readings = [LineRead("Ngày maiả đòi", 0.998), LineRead("Ngày mai ả đòi", 0.97), LineRead("Ngày mai ả đòi", 0.98)]
    assert decide_line(readings, LineRead("Ngày mai  đòi", 0.99), 0.45).text == "Ngày mai ả đòi"


def test_one_letter_read_with_little_confidence_is_marked_for_review():
    assert decide_line([LineRead("Ừ", 0.46)], LineRead("ù", 0.7), 0.45) == LineRead("Ừ", DOUBTFUL_CONFIDENCE)
    assert decide_line([LineRead("m", 0.51)], LineRead("m", 0.6), 0.45, faint=True) is None
    assert decide_line([LineRead("m", 0.51)], LineRead("x", 0.6), 0.45) is None
    assert decide_line([LineRead("Ừ", 0.97)], LineRead("U", 0.95), 0.45).text == "Ừ"


def test_reading_without_any_letter_is_no_line():
    assert decide_line([LineRead("...", 0.9)], LineRead("", 0.0), 0.45) is None


def test_more_complete_reading_of_the_same_row_wins_and_other_rows_are_added():
    first = [LineRead("ta nói nhé", 0.99, (300, 50, 500, 90)), LineRead("dòng hai", 0.98, (300, 100, 500, 140))]
    second = [LineRead("Vậy ta nói nhé", 0.98, (200, 45, 505, 92)), LineRead("dòng một", 0.97, (300, 0, 500, 40))]
    assert [line.text for line in merge_lines(first + second)] == ["dòng một", "Vậy ta nói nhé", "dòng hai"]


def test_garbled_longer_reading_does_not_replace_a_sure_one():
    lines = [LineRead("Chàng ấy", 0.98, (0, 50, 200, 90)), LineRead("Chàng ày bàm gọ", 0.79, (0, 20, 260, 110))]
    assert [line.text for line in merge_lines(lines)] == ["Chàng ấy"]


def test_short_doubtful_mark_next_to_a_sure_line_is_dropped():
    lines = [LineRead("Đi thôi", 0.98, (0, 50, 200, 90)), LineRead("c", DOUBTFUL_CONFIDENCE, (0, 0, 20, 30))]
    assert [line.text for line in merge_lines(lines)] == ["Đi thôi"]


def test_parts_of_one_row_are_joined_in_reading_order():
    lines = [LineRead("ngươi là", 0.98, (100, 50, 200, 90)), LineRead("Ý", 0.9, (60, 42, 85, 88))]
    assert join_lines(merge_lines(lines)) == ("Ý ngươi là", 0.9)


def test_translucent_watermark_on_the_subtitle_row_disappears_but_grey_subtitles_stay():
    image = np.zeros((60, 900, 3), np.uint8)
    image[20:45, 50:850:9] = 110  # watermark across the whole row
    image[15:45, 440:460] = 255  # one short word
    cleaned = keep_bright(image)
    assert cleaned[:, :430].max() == 0
    assert (cleaned[15:45, 440:460] == 255).all()

    grey = np.zeros((60, 900, 3), np.uint8)
    grey[20:45, 50:850:9] = 150
    assert (keep_bright(grey) == grey).all()


def test_clean_reading_beats_a_longer_one_mixed_with_the_background():
    lines = [LineRead("Cô Vần A", 0.94, (762, 106, 1361, 175)), LineRead("Cô Vân", 0.987, (759, 95, 969, 183))]
    assert [line.text for line in merge_lines(lines)] == ["Cô Vân"]


def test_faint_line_is_marked_and_gives_way_to_a_bright_one():
    faint = decide_line([LineRead("Chờ ta với", 0.99)], LineRead("Ch ta vi", 0.9), 0.45, faint=True)
    assert faint == LineRead("Chờ ta với", FAINT_CONFIDENCE)
    bright = LineRead("Đi thôi", 0.98, (300, 50, 500, 90))
    assert merge_lines([LineRead(faint.text, faint.confidence, (0, 50, 200, 90)), bright]) == [bright]


def test_marks_of_one_or_two_letters_that_are_no_syllable_are_dropped():
    assert decide_line([LineRead("zđ", 0.5)], LineRead("zd", 0.6), 0.45) is None
    assert decide_line([LineRead("OK", 0.95)], LineRead("OK", 0.95), 0.45).text == "OK"


def test_tiny_second_row_next_to_a_sure_line_is_dropped():
    lines = [LineRead("Vạn tiền bối!", 0.98, (0, 50, 200, 90)), LineRead("e", 0.99, (90, 100, 110, 130))]
    assert [line.text for line in merge_lines(lines)] == ["Vạn tiền bối!"]


WATERMARK = [LineRead("Website duy nhat, nhanh nhat tai SITE.COM", 0.99, (400, 100, 1300, 160))]


def test_pieces_of_the_permanent_watermark_are_recognised():
    assert is_overlay(LineRead("te duy nhat, nhnh", 0.9), (420, 104, 700, 158), True, WATERMARK)
    assert is_overlay(LineRead("Website duy nhat, nhanh nht tai SITE.COM", 1.0), (398, 98, 1305, 161), False, WATERMARK)


def test_subtitle_with_words_of_the_watermark_is_not_taken_for_it():
    assert not is_overlay(LineRead("Nhanh nhat", 0.99), (760, 98, 980, 161), False, WATERMARK)
    assert not is_overlay(LineRead("Nhanh nhat", 0.99), (760, 10, 980, 70), True, WATERMARK)  # another row
    assert not is_overlay(LineRead("Vậy sao?", 0.99), (760, 98, 980, 161), True, WATERMARK)  # dim, other words


def test_doubtful_words_are_weighed_again_with_the_readings_of_the_same_line():
    readings = [LineRead("Ghắc là có", 0.9), LineRead("Ghắc là có", 0.92), LineRead("xx", 0.2)]
    asked = []

    def respell(text, used):
        asked.append((text, [r.text for r in used]))
        return "Chắc là có"

    line = decide_line(readings, LineRead("Chc là có", 0.95), 0.45, respell=respell)
    assert line.text == "Chắc là có"
    assert asked == [("Ghắc là có", ["Ghắc là có", "Ghắc là có"])]


def test_empty_sides_next_to_the_text_are_cut_off():
    line = np.zeros((60, 900, 3), np.uint8)
    line[10:50, 400:500] = 240
    line[20:30, 100:140] = 90  # dim remains of the scene
    trimmed = trim_sides(line)
    assert 100 < trimmed.shape[1] < 160
    assert trimmed.shape[0] == 60
    assert np.count_nonzero(trimmed.max(axis=2) == 240) == 40 * 100


def test_line_without_empty_sides_or_without_any_text_is_not_cut():
    full = np.zeros((60, 300, 3), np.uint8)
    full[10:50, 5:295] = 240
    assert trim_sides(full).shape == full.shape
    assert trim_sides(np.zeros((60, 300, 3), np.uint8)).shape == (60, 300, 3)


def test_dark_letters_on_a_light_box_are_read_from_the_negative(monkeypatch):
    raw = np.full((80, 400, 3), 240, np.uint8)
    reader = StableCueReader.__new__(StableCueReader)
    unsure = LineRead("Chúng ta phi ròi", DOUBTFUL_CONFIDENCE, (10, 10, 300, 50))
    sure = LineRead("Chúng ta phải rời", 0.99, (12, 10, 302, 50))
    monkeypatch.setattr(reader.__class__, "_read_bright_text", lambda self, *a: [unsure])
    monkeypatch.setattr(reader.__class__, "_read_images", lambda self, images, *a: [sure] if images[0][0].max() < 20 else [])
    assert reader.read(raw, raw, 0.45) == [sure]


def test_unreadable_piece_of_the_watermark_is_no_line_for_review(monkeypatch):
    picture = np.zeros((200, 1500, 3), np.uint8)
    cv2.putText(picture, "Website", (430, 145), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (250, 250, 250), 4)

    def read_row(vietnamese: str):
        reader = StableCueReader.__new__(StableCueReader)
        reader._overlays = WATERMARK
        monkeypatch.setattr(reader, "_cross_read", lambda strip: LineRead("", 0.0))
        monkeypatch.setattr(reader, "_vietnamese_read", lambda image: LineRead(vietnamese, 0.95))
        return reader._read_row((400, 100, 800, 160), picture, picture, 0.45)

    assert read_row("Website duv nh") == (None, True)
    # Other words at the same place: the user decides
    assert read_row("Đi thôi nào")[0] == LineRead("Đi thôi nào", DOUBTFUL_CONFIDENCE, (400, 100, 800, 160))


def _line_with_rim(letter: int, rim: int) -> np.ndarray:
    line = np.zeros((80, 300, 3), np.uint8)
    for x in range(20, 280, 40):
        cv2.rectangle(line, (x, 20), (x + 14, 60), (rim,) * 3, -1)
        cv2.rectangle(line, (x + 4, 24), (x + 10, 56), (letter,) * 3, -1)
    return line


def test_grey_rim_around_bright_letters_does_not_become_ink():
    """Soft edges and glow around the letters close the gaps of small accents."""
    prepared = prepare_hardsub_line_rgb(_line_with_rim(255, 160))
    assert prepared[40, 8 + 27].max() <= 20  # the letter
    assert prepared[40, 8 + 21].min() >= 240  # its rim


def test_dim_letters_still_become_ink():
    prepared = prepare_hardsub_line_rgb(_line_with_rim(140, 0))
    assert prepared[40, 8 + 27].max() <= int(prepared[40, 8 + 38].min()) - 80


def test_mark_inside_the_line_that_only_one_recognizer_sees_is_a_speck():
    assert reconcile("sẽ không,tan rã", "sě khng-tan rã") == "sẽ không tan rã"
    assert reconcile("loạn:thế Xuân, Thu", "loạn thế Xuân Thu") == "loạn thế Xuân Thu"
    assert reconcile("Được, đi thôi.", "Đuợc, đi thôi.") == "Được, đi thôi."
    assert reconcile("Được, đi thôi", "Đuợc，đi thôi") == "Được, đi thôi"  # the wide comma of Chinese fonts


def test_dot_that_touches_the_edge_of_the_box_belongs_to_its_letter():
    picture = np.zeros((120, 200, 3), np.uint8)
    cv2.rectangle(picture, (60, 40), (70, 70), (255,) * 3, -1)  # a letter
    cv2.rectangle(picture, (62, 76), (68, 82), (255,) * 3, -1)  # the dot below it, cut by the box
    picture[84:, 150:] = 255  # bright background that reaches into the box
    picture[70:84, 170:] = 255
    line = clean_line(picture, (20, 30, 180, 80))
    assert line.shape == (50, 160, 3)
    assert line[48, 45].min() > 200
    assert line[45, 155].max() == 0


def test_white_letters_on_strong_blue_are_cleaned_without_a_warning():
    picture = np.zeros((60, 100, 3), np.uint8)
    picture[:] = (255, 0, 0)
    picture[25:40, 40:50] = 255
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert clean_line(picture, (10, 10, 90, 50))[20, 35].min() > 200

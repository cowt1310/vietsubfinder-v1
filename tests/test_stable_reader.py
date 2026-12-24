"""Decisions of the reader that combines AsterNet with the multilingual recognizer."""

import threading
import warnings

import cv2
import numpy as np
import pytest

from vsf_core.stable_reader import (
    DOUBTFUL_CONFIDENCE,
    FAINT_CONFIDENCE,
    LineRead,
    StableCueReader,
    agreement,
    clean_line,
    decide_line,
    is_foreign_line,
    is_ghost,
    is_overlay,
    join_lines,
    keep_bright,
    merge_lines,
    original_lines,
    reconcile,
    remove_border_background,
    rows_of_letters,
    trim_sides,
    with_end_dots,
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
    reader._local = threading.local()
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


def _line_with_dots(count: int, y: int = 62, scene: tuple[int, int, int] = (40, 30, 30)) -> np.ndarray:
    """Letters up to x = 296, then dots of 8 pixels every 14; everything has a dark outline."""
    picture = np.full((100, 600, 3), scene, np.uint8)
    shapes = [((x, 38), (x + 16, 66)) for x in range(118, 290, 27)]
    shapes += [((306 + 14 * i, y), (306 + 14 * i + 7, y + 7)) for i in range(count)]
    for (x1, y1), (x2, y2) in shapes:
        cv2.rectangle(picture, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 0), -1)
    for a, b in shapes:
        cv2.rectangle(picture, a, b, (255, 255, 255), -1)
    return picture


@pytest.mark.parametrize("right", [304, 309, 316, 323, 330, 338])
@pytest.mark.parametrize("scene", [(40, 30, 30), (60, 120, 255)])
def test_ellipsis_that_the_box_cuts_is_read_whole(right, scene):
    picture = _line_with_dots(3, scene=scene)
    box = with_end_dots(picture, (90, 25, right, 80))
    assert box[:2] == (90, 25) and box[3] == 80
    end = clean_line(picture, box)[:, 301 - 90 :].max(axis=2) > 200
    assert cv2.connectedComponents(end.astype(np.uint8))[0] - 1 == 3


def test_box_without_an_ellipsis_at_its_end_stays_as_it_is():
    box = (90, 25, 316, 80)
    assert with_end_dots(_line_with_dots(0), box) == box
    assert with_end_dots(_line_with_dots(1), box) == box  # a full stop is small enough to be inside
    assert with_end_dots(_line_with_dots(3, y=40), box) == box  # sparks beside the letters
    assert with_end_dots(_line_with_dots(3), (90, 25, 380, 80)) == (90, 25, 380, 80)
    far = np.roll(_line_with_dots(3), 90, axis=1)  # the line of somebody else, further to the right
    assert with_end_dots(far, box) == box
    assert with_end_dots(np.zeros((100, 600, 3), np.uint8), box) == box


def test_white_letters_on_strong_blue_are_cleaned_without_a_warning():
    picture = np.zeros((60, 100, 3), np.uint8)
    picture[:] = (255, 0, 0)
    picture[25:40, 40:50] = 255
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert clean_line(picture, (10, 10, 90, 50))[20, 35].min() > 200


def test_watermark_of_the_last_video_is_forgotten():
    from vsf_core.ocr_engine import SubtitleOCREngine

    engine = SubtitleOCREngine(language="vi", prefer_gpu=False)
    engine._stable_reader()._overlays = WATERMARK
    engine.learn_overlays(None)
    assert engine._stable_reader()._overlays == []


def test_line_in_a_box_much_taller_than_its_text_is_read_again_from_a_tighter_box(monkeypatch):
    reader = StableCueReader.__new__(StableCueReader)
    picture = np.zeros((200, 1000, 3), np.uint8)
    tall, tight = (300, 0, 700, 150), (330, 60, 660, 130)

    def find_rows(image, offset, shape):
        return [tall] if image.shape == picture.shape else [tuple(np.subtract(tight, (300, 0, 300, 0)).tolist())]

    def read_row(box, *_):
        sure = box == tight
        return LineRead("Hắn..." if sure else "Hán", 0.99 if sure else 0.9, box), sure

    monkeypatch.setattr(reader, "_find_rows", find_rows)
    monkeypatch.setattr(reader, "_read_row", read_row)
    lines = reader._read_images([(picture, 0)], picture, picture, 0.45)
    assert [(line.text, line.box) for line in lines] == [("Hắn...", tight)]


def _reader(rows_of, texts) -> StableCueReader:
    """A reader whose networks are replaced: rows_of(image) gives boxes, texts maps the top of a box to its text."""
    reader = StableCueReader.__new__(StableCueReader)
    reader._overlays, reader._local = [], threading.local()
    reader._find_rows = lambda image, offset, shape: rows_of(image)

    def read_row(box, raw, darkest, minimum):
        text = texts(box)
        return (LineRead(text, 0.99, box), True) if text else (None, True)

    reader._read_row = read_row
    return reader


def test_upper_line_that_the_region_cuts_off_is_read_from_the_picture_above():
    region, above = np.zeros((190, 1700, 3), np.uint8), np.zeros((100, 1700, 3), np.uint8)
    above[70:95, 700:1000] = 255  # something is there

    def rows(image):
        if image.shape[0] == 190:
            return [(720, 0, 980, 30), (650, 40, 1050, 105)]
        return [(700, 62, 1000, 130), (650, 140, 1050, 205)]

    texts = {0: "cut", 40: "lower", 140: "lower", 62: "upper"}
    reader = _reader(rows, lambda box: texts[box[1]])
    lines = reader.read(region, region, 0.45, (above, above))
    assert [line.text for line in lines] == ["upper", "lower"]
    assert [line.box[1] for line in lines] == [-38, 40]


def test_line_above_a_chinese_line_belongs_to_the_subtitle_but_a_sign_on_the_side_does_not():
    region, above = np.zeros((190, 1700, 3), np.uint8), np.full((100, 1700, 3), 0, np.uint8)
    above[10:60, 100:1000] = 255

    def rows(image):
        if image.shape[0] == 190:
            return [(700, 0, 1000, 60)]
        return [(100, 20, 420, 80), (660, 25, 1040, 85), (700, 100, 1000, 160)]

    def text(box):
        return {20: "sign", 25: "Đi thôi"}.get(box[1])  # the row in the region is Chinese

    lines = _reader(rows, text).read(region, region, 0.45, (above, above))
    assert [line.text for line in lines] == ["Đi thôi"]


def test_nothing_above_is_searched_when_it_is_dark():
    region, above = np.zeros((190, 1700, 3), np.uint8), np.full((100, 1700, 3), 60, np.uint8)
    seen = []

    def rows(image):
        seen.append(image.shape[0])
        return [(650, 40, 1050, 105)]

    _reader(rows, lambda box: "lower").read(region, region, 0.45, (above, above))
    assert set(seen) == {190}


def test_letters_that_the_text_detector_overlooked_are_read_where_they_were_seen():
    region = np.zeros((190, 1700, 3), np.uint8)
    letters = np.zeros((127, 1133), np.uint8)
    letters[70:90, 500:640] = 255  # x 750..960 in the region
    reader = _reader(lambda image: [(890, 100, 960, 140)], lambda box: "Ồ, ồ..." if box[0] < 760 else "ồ.")
    assert [line.text for line in reader.read(region, region, 0.45, None, letters)] == ["Ồ, ồ..."]
    lone = _reader(lambda image: [], lambda box: "Đi" if 95 < box[1] < 110 else None)
    assert [line.text for line in lone.read(region, region, 0.45, None, letters)] == ["Đi"]


def test_upper_line_does_not_push_out_the_line_right_below_it():
    region, above = np.zeros((190, 1700, 3), np.uint8), np.zeros((100, 1700, 3), np.uint8)
    above[70:95, 700:1000] = 255

    def rows(image):
        if image.shape[0] == 190:
            return [(450, 2, 1250, 105)]  # the text detector took a bit of the upper line with it
        return [(400, 60, 1300, 141), (450, 130, 1250, 205)]

    texts = {2: "lower", 60: "upper", 130: "lower"}
    lines = _reader(rows, lambda box: texts[box[1]]).read(region, region, 0.45, (above, above))
    assert [line.text for line in lines] == ["upper", "lower"]


def test_sign_cut_by_the_upper_edge_is_no_part_of_the_line_in_the_middle():
    region = np.zeros((190, 1700, 3), np.uint8)
    boxes = {"sign": (146, 0, 401, 66), "line": (671, 99, 1053, 184)}
    reader = _reader(lambda image: list(boxes.values()), lambda box: next(k for k, b in boxes.items() if b == box))
    assert [line.text for line in reader.read(region, region, 0.45)] == ["line"]
    alone = _reader(lambda image: [boxes["sign"]], lambda box: "sign")
    assert [line.text for line in alone.read(region, region, 0.45)] == ["sign"]


def _letters(*rows: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros((190, 1700), np.uint8)
    for x1, y1, x2, y2 in rows:
        mask[y1:y2, x1:x2] = 255
    return mask


def test_lines_one_above_the_other_stay_two_lines_when_their_boxes_overlap():
    upper, lower = LineRead("Dường như đang", 0.99, (576, -32, 1150, 40)), LineRead("tích tụ một luồng", 0.99, (430, 0, 1299, 122))
    assert join_lines([upper, lower])[0] == "Dường như đang\ntích tụ một luồng"
    side_by_side = [LineRead("Ý ngươi", 0.9, (500, 40, 700, 100)), LineRead("là", 0.9, (690, 36, 760, 96))]
    assert join_lines(side_by_side)[0] == "Ý ngươi là"


def test_rows_of_letters_that_read_well_need_no_search_for_text():
    region = np.zeros((190, 1700, 3), np.uint8)
    searches = []

    def rows(image):
        searches.append(image.shape)
        return []

    reader = _reader(rows, lambda box: "dòng trên" if box[1] < 90 else "dòng dưới")
    lines = reader.read(region, region, 0.45, None, _letters((600, 40, 1100, 80), (650, 110, 1050, 150)))
    assert [line.text for line in lines] == ["dòng trên", "dòng dưới"]
    assert not searches


def test_rows_of_letters_that_do_not_read_well_are_searched_for_text():
    region = np.zeros((190, 1700, 3), np.uint8)
    reader = _reader(lambda image: [(640, 100, 1060, 160)], lambda box: "right" if box[1] == 100 else "")
    lines = reader.read(region, region, 0.45, None, _letters((650, 110, 1050, 150)))
    assert [line.text for line in lines] == ["right"]


def test_line_close_to_the_upper_edge_is_still_looked_for_above_the_region():
    region, above = np.zeros((190, 1700, 3), np.uint8), np.zeros((100, 1700, 3), np.uint8)
    above[40:80, 650:1050] = 255
    searches = []

    def rows(image):
        searches.append(image.shape[0])
        return [(650, 35, 1050, 85), (650, 105, 1050, 155)] if image.shape[0] == 290 else []

    reader = _reader(rows, lambda box: "dòng trên" if box[1] == 35 else "dòng dưới")
    near = reader.read(region, region, 0.45, (above, above), _letters((650, 10, 1050, 50)))
    assert [line.text for line in near] == ["dòng trên", "dòng dưới"]
    searches.clear()
    far = reader.read(region, region, 0.45, (above, above), _letters((650, 110, 1050, 150)))
    assert [line.text for line in far] == ["dòng dưới"]
    assert not searches


def test_short_upper_line_that_the_text_detector_misses_is_read_where_its_letters_were_seen():
    region, above = np.zeros((190, 1700, 3), np.uint8), np.zeros((100, 1700, 3), np.uint8)
    above[30:70, 820:880] = 255
    upper = np.zeros((100, 1700), np.uint8)
    upper[30:70, 820:880] = 255
    reader = _reader(lambda image: [(650, 105, 1050, 155)], lambda box: "- Ừ" if box[1] < 60 else "- dòng dưới")
    letters = _letters((650, 90, 1050, 130))  # low enough for one more line in the region
    assert [line.text for line in reader.read(region, region, 0.45, (above, above), letters)] == ["- dòng dưới"]
    lines = reader.read(region, region, 0.45, (above, above), letters, upper)
    assert [line.text for line in lines] == ["- Ừ", "- dòng dưới"]
    assert lines[0].box[1] == -80


@pytest.mark.parametrize("rows_above", [0, 2])
def test_line_whose_tops_reach_the_edge_is_read_with_what_is_above_it(rows_above):
    """Few pixels are missing, but without them and the margin the first letter is lost."""
    region, above = np.zeros((190, 1700, 3), np.uint8), np.zeros((100, 1700, 3), np.uint8)
    region[:30, 650:1050] = 255
    upper = np.zeros((100, 1700), np.uint8)
    if rows_above:
        above[-rows_above:, 700:720] = upper[-rows_above:, 700:720] = 255
    found = {290: [(640, 88, 1060, 138)]}  # in the region alone nothing
    reader = _reader(lambda image: found.get(image.shape[0], []), lambda box: "Cưỡng ép" if box[1] == 88 else "ưỡng ép")
    lines = reader.read(region, region, 0.45, (above, above), _letters((650, 0, 1050, 30)), upper)
    assert [line.text for line in lines] == ["Cưỡng ép"]


def test_chinese_row_does_not_call_for_a_search():
    region = np.zeros((190, 1700, 3), np.uint8)
    searches = []

    def rows(image):
        searches.append(image.shape)
        return []

    reader = _reader(rows, lambda box: "Đi thôi" if box[1] < 90 else "")  # an empty row stands for a foreign one
    lines = reader.read(region, region, 0.45, None, _letters((600, 40, 1100, 80), (650, 110, 1050, 150)))
    assert [line.text for line in lines] == ["Đi thôi"]
    assert not searches


def test_chinese_line_comes_back_marked_as_foreign():
    region = np.zeros((190, 1700, 3), np.uint8)
    reader = StableCueReader.__new__(StableCueReader)
    reader._overlays, reader._local = [], threading.local()
    reader._cross_read = lambda strip: LineRead("奈何不了尊主", 0.99)
    reader._find_rows = lambda image, offset, shape: []
    region[110:150, 650:1050] = 255
    assert reader.read(region, region, 0.45, None, _letters((650, 110, 1050, 150))) == [
        LineRead("奈何不了尊主", 0.99, reader._local.foreign[0].box, foreign=True)
    ]


def test_small_signs_read_as_chinese_are_no_line_of_the_subtitle():
    """A pattern on a sleeve passes for two strokes; the line of the original language is about as high as the other."""
    line = LineRead("Với tư chất của huynh", 1.0, (603, 31, 1125, 103))
    chinese = LineRead("以你资质", 1.0, (730, 107, 997, 195), foreign=True)
    pattern = LineRead("一人", 0.98, (878, 145, 977, 183), foreign=True)
    assert original_lines([pattern, chinese, chinese], [line]) == [chinese]
    assert original_lines([pattern], []) == [pattern]


def test_short_answer_above_or_below_a_real_line_is_kept_but_letters_elsewhere_are_not():
    long = LineRead("- Lý huynh sao lại nói vậy?", 0.99, (587, 140, 1141, 200))
    for box in ((806, 64, 922, 129), (590, 66, 700, 130), (806, 215, 922, 278)):  # same middle, same left side, below
        for text in ("Vũ", "ừ"):
            assert (LineRead(text, 0.99, box) in merge_lines([LineRead(text, 0.99, box), long])) == (text == "Vũ")
        answer = LineRead("- Vũ", 0.99, box)
        assert sorted(line.text for line in merge_lines([answer, long])) == ["- Lý huynh sao lại nói vậy?", "- Vũ"]
        assert merge_lines([LineRead("- Vũ", DOUBTFUL_CONFIDENCE, box), long]) == [long]
    for box in ((1300, 64, 1416, 129), (850, 100, 870, 120)):  # on the side; a small mark of the scene
        assert merge_lines([LineRead("ở", 0.99, box), long]) == [long]


def test_two_rows_that_touch_are_told_apart_but_accents_stay_with_their_letters():
    mask = _letters((600, 40, 1100, 76), (650, 90, 1050, 126))
    mask[76:90, 700:706] = 255  # a long "y" reaches the row below
    mask[30:37, 610:620] = 255  # a dot above
    boxes = rows_of_letters(mask, (190, 1700, 3))
    assert len(boxes) == 2
    assert boxes[0][1] <= 30 and 76 <= boxes[0][3] <= 92
    assert 78 <= boxes[1][1] <= 90 and boxes[1][3] >= 126


@pytest.mark.parametrize("height", [190, 290, 400, 700])  # of the region
@pytest.mark.parametrize("gaps", [(6, 8), (8, 5), (0, 0), (0, 7), (3, 0)])  # between the rows
def test_three_rows_are_told_apart_whatever_the_height_of_the_region(height, gaps):
    """Two Vietnamese lines and the Chinese one: a high region must not make them pass for a single row."""
    mask, y, rows = np.zeros((height, 1152), np.uint8), 40, []
    for (x1, x2), gap in zip([(405, 749), (312, 842), (370, 780)], (*gaps, 0)):
        mask[y + 9 : y + 28, x1:x2] = 255  # letters without an ascender
        mask[y : y + 9, x1 + 40 : x1 + 60] = 255  # an accent on a capital letter
        mask[y + 28 : y + 36, x2 - 60 : x2 - 50] = 255  # a tail
        rows.append((y, y + 36))
        y += 36 + gap
    boxes = rows_of_letters(mask, (height, 1152, 3))
    assert len(boxes) == 3
    for (top, bottom), box in zip(rows, boxes):
        assert abs(box[1] - top) <= 10 and abs(box[3] - bottom) <= 10


@pytest.mark.parametrize("thin_at", [0, 9, 17])  # rows below the tails
def test_thin_line_of_the_scene_between_two_rows_does_not_cut_the_tails_off(thin_at):
    """What touches the edge of a box is painted over: without their tails "ngươi duyên" would become "nươi du ên"."""
    mask = np.zeros((120, 1024), np.uint8)
    mask[54:79, 240:780] = 255
    mask[79:87, 392:408] = mask[79:87, 633:645] = 255  # the tails of "g" and "y"
    mask[87:105, 463:466] = 255  # the thin line, thinner in one place
    mask[87 + thin_at, 464:466] = 0
    mask[105:120, 389:490] = 255  # the Chinese line, which the region cuts
    upper, lower = rows_of_letters(mask, (120, 1024, 3))
    assert upper[1] <= 48 and 90 <= upper[3] <= 105
    assert 87 <= lower[1] <= 102 and lower[3] == 120


@pytest.mark.parametrize("height", [120, 190, 400])
def test_accents_that_stand_apart_belong_to_their_line(height):
    mask = np.zeros((height, 1152), np.uint8)
    mask[60:84, 540:612] = 255  # a capital letter
    mask[52:57, 560:590] = 255  # a circumflex above it
    mask[45:49, 560:590] = 255  # a tilde above that
    mask[87:91, 570:576] = 255  # a dot below
    ((_, top, _, bottom),) = rows_of_letters(mask, (height, 1152, 3))
    assert top <= 45 and bottom >= 91


@pytest.mark.parametrize("left", [13, 18, 22, 26])  # rows of the upper line that the region still has
@pytest.mark.parametrize("gap", [2, 4, 6])
def test_rest_of_a_line_that_the_region_cuts_is_no_accent_of_the_next_one(left, gap):
    mask = np.zeros((130, 1152), np.uint8)
    mask[:left, 397:757] = 255
    mask[left + gap : left + gap + 37, 325:827] = 255
    lower = rows_of_letters(mask, (195, 1728, 3))[-1]
    assert lower[1] >= int(1.5 * left)


def test_row_with_more_bright_strokes_beside_it_is_searched_for_text():
    """The mask holds only a piece of the line."""
    region = np.zeros((190, 1700, 3), np.uint8)
    region[110:150, 500:1200:12] = 255
    reader = _reader(lambda image: [(490, 100, 1210, 160)], lambda box: "một mẩu" if box[0] > 700 else "cả dòng")
    lines = reader.read(region, region, 0.45, None, _letters((900, 110, 1050, 150)))
    assert [line.text for line in lines] == ["cả dòng"]


def test_row_with_a_word_that_does_not_exist_is_searched_for_text():
    region = np.zeros((190, 1700, 3), np.uint8)
    reader = _reader(lambda image: [(640, 95, 1060, 160)], lambda box: "tranh đấu giữa" if box[1] == 95 else "tranh đấuiữa")
    lines = reader.read(region, region, 0.45, None, _letters((650, 110, 1050, 150)))
    assert [line.text for line in lines] == ["tranh đấu giữa"]


def test_dim_pixels_fade_out_and_bright_ones_stay():
    rng = np.random.default_rng(5)
    for low in (0, 120, 180):
        picture = rng.integers(low, 256, (60, 300, 3), dtype=np.uint8)
        share = np.clip((picture.max(axis=2).astype(np.float32) - 120.0) / 60.0, 0.0, 1.0)
        assert np.array_equal(keep_bright(picture), np.rint(picture * share[:, :, None]).astype(np.uint8))
    dark = np.full((60, 300, 3), 150, np.uint8)
    assert keep_bright(dark) is dark


def _text_on(background: tuple[int, int, int], text: tuple[int, int, int], outline=None) -> np.ndarray:
    picture = np.full((80, 500, 3), background, np.uint8)
    for color, width in ((outline, 14), (text, 5)):
        if color is not None:
            cv2.putText(picture, "Hello you", (40, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, width)
    return picture


def test_text_that_only_the_darkest_picture_shows_is_a_ghost():
    """One frame of the next subtitle got into the span of a scene: its outline is there, its letters are the scene."""
    box = (0, 0, 500, 80)
    scene, navy = (30, 20, 170), (90, 10, 10)
    assert is_ghost(np.full((80, 500, 3), scene, np.uint8), _text_on((15, 10, 60), scene, navy), box)
    shown = _text_on((60, 60, 60), (255, 255, 255), navy)
    assert not is_ghost(shown, _text_on((10, 10, 10), (240, 240, 240), navy), box)
    # A span with a frame without the text: only the raw picture is good
    assert not is_ghost(shown, _text_on((40, 40, 40), (110, 110, 110), navy), box)
    dark_letters = _text_on((230, 230, 230), (20, 20, 20))
    assert not is_ghost(cv2.bitwise_not(dark_letters), cv2.bitwise_not(dark_letters), box)
    letters_on_light = _text_on((200, 200, 200), (90, 90, 90))
    assert not is_ghost(letters_on_light, cv2.subtract(letters_on_light, np.full_like(letters_on_light, 10)), box)


def test_line_that_left_before_the_end_of_its_span_is_read_from_the_single_frame():
    """Every pixel of its letters is dark in some frame, so the darkest picture has lost them."""
    raw, darkest = np.full((190, 1700, 3), 90, np.uint8), np.full((190, 1700, 3), 40, np.uint8)
    reader = StableCueReader.__new__(StableCueReader)
    reader._find_rows = lambda image, offset, shape: [(700, 60, 900, 120)] if image.max() == 90 else []

    def read_row(box, frame, picture, minimum):
        return (LineRead("Phá!", 0.99, box), True) if picture is raw else (None, False)

    reader._read_row = read_row
    assert [line.text for line in reader._read_bright_text(raw, darkest, 0.45)] == ["Phá!"]


@pytest.mark.parametrize("confidence, expected", [(0.5, ["Lão phu"]), (0.99, ["Ồ", "Lão phu"])])
def test_doubtful_letter_above_a_real_line_is_left_out(confidence, expected):
    """A glint in the row above passed for a stroke of a letter."""
    region, letters = np.zeros((190, 1700, 3), np.uint8), np.zeros((190, 1700), np.uint8)
    letters[10:50, 840:880] = letters[80:120, 640:1080] = 255
    reader = _reader(lambda image: [], lambda box: "")

    def read_row(box, raw, darkest, minimum):
        text, sure = ("Ồ", confidence) if box[1] < 60 else ("Lão phu", 0.99)
        return LineRead(text, sure, box), sure > 0.9

    reader._read_row = read_row
    assert [line.text for line in reader.read(region, region, 0.45, letters=letters)] == expected


@pytest.mark.parametrize(
    "cross, readings, text, reads",
    [
        (LineRead("x7", 0.4), [LineRead("..ơ", 0.3), LineRead("đ,,", 0.5)], None, 2),  # nothing to be read here
        (LineRead("Lão phu", 0.7), [LineRead("Lão phu", 0.6), LineRead("Lão phu", 0.6)], "Lão phu", 5),
        (LineRead("x7", 0.4), [LineRead("..ơ", 0.3), LineRead("Lão phu", 0.95)], "Lão phu", 8),
        (LineRead("Lão phu ta", 0.9), [LineRead("..ơ", 0.3), LineRead("đ,,", 0.5)], "Lão phu ta", 8),
    ],
)
def test_row_that_neither_recognizer_can_read_is_given_up_early(cross, readings, text, reads):
    asked = []
    reader = StableCueReader.__new__(StableCueReader)
    reader._overlays = []
    reader._cross_read = lambda strip: cross
    reader._vietnamese_read = lambda image: asked.append(image) or readings[min(len(asked), len(readings)) - 1]
    reader._respell = lambda clean, other, text, used: text
    picture = np.zeros((100, 400, 3), np.uint8)
    cv2.putText(picture, "Lao phu", (120, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    line, _ = reader._read_row((100, 20, 300, 75), picture, picture, 0.45)
    assert (line and line.text) == text
    assert len(asked) == reads

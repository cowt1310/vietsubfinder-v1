"""Two people speak at once: each line is a subtitle of its own, with its own time (project owner's rule)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from vsf_core import pipeline
from vsf_core.cleaner import CleanChange, CleanReport, clean_subtitles_offline, rescue_lost_lines, restore_change
from vsf_core.models import CandidateSegment, ScanConfig, SubtitleEntry
from vsf_core.stable_reader import LineRead

A, B, C = "Vì tiên thuật", "Lý Nguyên ngày thường vốn không phải kẻ lỗ mãng", "Ta sẽ mở đại trận ra"
A_CN, B_CN, C_CN = "为了仙术", "李元平日并非鲁莽之人", "我来开启大阵"


def _scan(monkeypatch, pieces, added=None):
    """
    What the pipeline makes of (start_ms, end_ms, continues, rows, chinese rows) segments. Rows are 40 px high, the
    last one stands at the bottom, and every pixel row of the pictures says how high it is.
    """
    region = np.repeat(np.arange(200, dtype=np.uint8), 100).reshape(200, 100, 1).repeat(3, axis=2)
    segs = []
    for i, (start, end, continues, *_) in enumerate(pieces):
        mark = np.full((200, 100, 3), i, np.uint8)
        segs.append(CandidateSegment(start, end, region, region, [], mark, continues=continues))
    monkeypatch.setattr(pipeline, "iter_original_segments", lambda **_: iter(segs))
    monkeypatch.setattr(pipeline, "learn_static_overlay", lambda *_: None)

    class Engine:
        def learn_overlays(self, image) -> None: ...

        def read_cue(self, raw, darkest, *more):
            _, _, _, rows, chinese = pieces[int(darkest[0, 0, 0])]
            top = 120 - 50 * len(rows)
            lines = [LineRead(t, 0.99, (0, top + 50 * k, 100, top + 50 * k + 40)) for k, t in enumerate(rows) if t]
            return lines + [LineRead(t, 0.99, (0, 130 + 30 * k, 100, 155 + 30 * k), foreign=True) for k, t in enumerate(chinese)]

    return pipeline.run_extraction_pipeline(
        "x.mp4", ScanConfig(detector="original"), ocr_engine=Engine(), on_entry_added=added
    )


def _said(entries):
    return [(e.start_ms, e.end_ms, e.text) for e in entries]


def test_a_second_speaker_answers_while_the_first_line_stays(monkeypatch) -> None:
    pieces = [(1000, 1600, False, ["", "- " + B], [B_CN]), (1600, 2400, True, ["- " + A, "- " + B], [A_CN, B_CN])]
    assert _said(_scan(monkeypatch, pieces)) == [(1000, 2400, B), (1600, 2400, A)]


def test_every_line_keeps_its_own_time_when_the_line_above_changes(monkeypatch) -> None:
    pieces = [
        (1000, 2600, False, ["- " + A, "- " + B], [A_CN, B_CN]),
        (2600, 3000, True, ["- " + C, "- " + B], [C_CN, B_CN]),
        (3000, 4000, True, [C, ""], [C_CN]),
    ]
    assert _said(_scan(monkeypatch, pieces)) == [(1000, 2600, A), (1000, 3000, B), (2600, 4000, C)]


@pytest.mark.parametrize(
    "rows, expected",
    [
        (["- " + A, "- " + B], [A, B]),
        (["- " + A, B], [A, B]),  # the scene hid the second dash
        ([A, "- " + B], [A, B]),
        (["- " + A, "vô thượng", "- " + B], [A + "\nvô thượng", B]),
        (["- " + A, "vô thượng", B], ["- " + "\n".join([A, "vô thượng", B])]),  # who says the second row?
        ([A, B], [A + "\n" + B]),
        (["- " + A], ["- " + A]),
    ],
)
def test_dashes_tell_two_speakers_apart(monkeypatch, rows, expected) -> None:
    pieces = [(1000, 1300, False, rows, [A_CN]), (1300, 2600, True, rows, [A_CN])]
    assert _said(_scan(monkeypatch, pieces)) == [(1000, 2600, text) for text in expected]


def test_picture_of_a_line_shows_that_line_only(monkeypatch) -> None:
    """An AI that sees both lines, or half of the other one, would write both into each of the two subtitles."""
    pieces = [(1000, 2600, False, [A, B], [A_CN, B_CN]), (2600, 3000, True, [C, B], [C_CN, B_CN])]
    for entry, (top, bottom) in zip(_scan(monkeypatch, pieces), ((20, 60), (70, 110), (20, 60))):
        picture = cv2.imdecode(np.frombuffer(entry.crop_jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert top - 15 <= picture[2].mean() <= top and bottom <= picture[-3].mean() + 3 <= bottom + 10


@pytest.mark.parametrize("continues, chinese", [(False, B_CN), (True, C_CN)])
def test_a_line_that_is_said_again_is_not_the_line_that_stayed(monkeypatch, continues, chinese) -> None:
    pieces = [(1000, 1600, False, ["", B], [B_CN]), (1600, 2400, continues, [A, B], [A_CN, chinese])]
    assert _said(_scan(monkeypatch, pieces)) == [(1000, 1600, B), (1600, 2400, f"{A}\n{B}")]


def test_two_rows_of_one_sentence_stay_together(monkeypatch) -> None:
    """The scene can hide one of them for a moment; the Chinese line tells that nothing else is said."""
    rows = ["Con đường phù văn", "tương tự như nơi này"]
    pieces = [(1000, 2600, False, rows, [B_CN]), (2600, 3000, True, ["", rows[1]], [B_CN])]
    assert _said(_scan(monkeypatch, pieces))[0] == (1000, 2600, "\n".join(rows))
    pieces = [(1000, 2600, False, rows, []), (2600, 3000, True, ["Cơn đựờng phú xăn lIl", rows[1]], [])]
    assert _said(_scan(monkeypatch, pieces))[0][2] == "\n".join(rows)


def test_rows_arrive_complete_and_in_order(monkeypatch) -> None:
    pieces = [
        (1000, 2600, False, [A, B], []),
        (2600, 3000, True, [C, B], []),
        (3000, 3500, True, [C, ""], []),
        (5000, 6000, False, ["Đi thôi"], []),
    ]
    seen = []
    entries = _scan(monkeypatch, pieces, lambda e: seen.append((e.index, e.start_ms, e.end_ms, e.text)))
    assert seen == [(e.index, e.start_ms, e.end_ms, e.text) for e in entries]
    assert seen == [(1, 1000, 2600, A), (2, 1000, 3000, B), (3, 2600, 3500, C), (4, 5000, 6000, "Đi thôi")]


def test_what_was_read_before_an_error_still_arrives(monkeypatch) -> None:
    arrived = []
    with pytest.raises(ValueError):  # the third piece cannot be unpacked
        _scan(monkeypatch, [(1000, 2000, False, [A], []), (3000, 4000, False, [B], []), (5000, 6000, False)], arrived.append)
    assert _said(arrived) == [(1000, 2000, A), (3000, 4000, B)]


def test_a_text_that_never_leaves_does_not_hold_back_the_others(monkeypatch) -> None:
    others = [("Đi thôi", "Người đâu cả rồi", "Ta không quên đâu")[i % 3] for i in range(90)]
    pieces = [(i * 1000, i * 1000 + 1000, i > 0, [text, B], []) for i, text in enumerate(others)]
    arrived = []
    entries = _scan(monkeypatch, pieces, lambda e: arrived.append(e))
    assert [e.text for e in entries if e.text != B] == others
    assert len(arrived) == len(entries)
    shown = [e for e in entries if e.text == B]
    assert shown[0].start_ms == 0 and shown[-1].end_ms == 90_000 and max(e.end_ms - e.start_ms for e in shown) <= 31_000


# ---------------------------------------------------------------- the filter


@pytest.fixture(params=[2600, 3000])
def together(request) -> list[SubtitleEntry]:
    return [SubtitleEntry(1, 1000, 2600, A, 0.99), SubtitleEntry(2, 1000, request.param, B, 0.99)]


def test_filter_keeps_two_lines_that_begin_together(together) -> None:
    report = clean_subtitles_offline(together)
    assert _said(rescue_lost_lines(together, report).entries) == _said(together)


@pytest.mark.parametrize("lost", [0, 1])
def test_safety_net_does_not_trade_one_line_for_the_other(together, lost) -> None:
    report = clean_subtitles_offline(together)
    del report.entries[lost]
    rescued = rescue_lost_lines(together, report)
    assert sorted(_said(rescued.entries)) == sorted(_said(together))
    assert sorted(c.before_text for c in rescued.changes) == sorted([A, B])


def test_credits_beside_a_line_go_and_the_line_stays() -> None:
    rows = [SubtitleEntry(1, 1000, 2600, "Vietsub bởi HHPANDA.ME", 0.99), SubtitleEntry(2, 1000, 2600, B, 0.99)]
    report = clean_subtitles_offline(rows)
    assert _said(rescue_lost_lines(rows, report).entries) == [(1000, 2600, B)]
    report.entries.clear()
    assert _said(rescue_lost_lines(rows, report).entries) == [(1000, 2600, B)]


def test_putting_a_line_back_leaves_the_one_beside_it(together) -> None:
    a, b = together
    joined = SubtitleEntry(1, 1000, 2600, A, 0.99)
    merged = CleanChange("merged", 1000, 2600, A, A, "", [a])
    kept = CleanChange("keep", b.start_ms, b.end_ms, B, B)
    report = CleanReport([joined, b], [merged, kept], merged_count=0)
    assert restore_change(report, merged)
    assert sorted(_said(report.entries)) == sorted(_said(together)) and kept in report.changes

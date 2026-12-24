"""No subtitle that was read clearly may disappear on its way through the junk filter and the AI."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import vsf_core.ai_cleaner as ai
import vsf_core.vision_cleaner as vision
from vsf_core.ai_cleaner import AICleanerConfig, ai_change_is_safe, judge_ai_answers
from vsf_core.cleaner import CleanOptions, clean_subtitles_offline, rescue_lost_lines, restore_change
from vsf_core.models import SubtitleEntry

LINES = [
    "Báo", "Là quỷ dị", "Nhận lỗi", "Đi", "Hướng đi này", "Ta thân ở trong ánh sáng", "Ai?", "10",
    "Mười ba năm rồi", "Tư Mã Lăng hống hách ngạo mạn", "Vâng", "Con rối ta nhờ Hứa Thanh làm",
]


def _row(start: int, end: int, text: str, conf: float = 1.0, crop: bytes | None = None) -> SubtitleEntry:
    return SubtitleEntry(0, start, end, text, conf, crop)


def _crop() -> bytes:
    return cv2.imencode(".jpg", np.zeros((40, 200, 3), np.uint8))[1].tobytes()


def _film(crop: bytes | None = None) -> list[SubtitleEntry]:
    rows = [_row(i * 3000, i * 3000 + 1500, t, 0.99, crop) for i, t in enumerate(LINES * 3)]
    rows.append(_row(200_000, 201_000, "[Vietsub bởi ABC.ME]", 0.99, crop))
    rows.append(_row(203_000, 204_000, "_/-_", 0.4, crop))
    return rows


# ---------------------------------------------------------------- offline


@pytest.mark.parametrize("gap", [80, 120, 200, 320, 560, 1120])
def test_the_same_line_shown_twice_stays_two_lines(gap: int) -> None:
    rows = [_row(1000, 2000, "Nhận lỗi"), _row(2000 + gap, 4000, "Nhận lỗi")]
    assert [(e.start_ms, e.end_ms) for e in clean_subtitles_offline(rows).entries] == [(1000, 2000), (2000 + gap, 4000)]


@pytest.mark.parametrize("gap", [0, 1, 42])
def test_pieces_of_one_line_are_joined_only_when_asked_for(gap: int) -> None:
    rows = [_row(1000, 2000, "Ông ta không dám lên nữa đâu"), _row(2000 + gap, 4000, "Ông tà không dám lên nữa đâu")]
    joined = clean_subtitles_offline(rows, CleanOptions(merge_duplicates=True))
    assert [(e.start_ms, e.end_ms) for e in joined.entries] == [(1000, 4000)]
    assert [(e.start_ms, e.end_ms) for e in clean_subtitles_offline(rows).entries] == [(1000, 2000), (2000 + gap, 4000)]


@pytest.mark.parametrize(
    "first, second",
    [("Chuyền bóng", "Chuyền bóng đi"), ("Quỷ dị", "Là quỷ dị"), ("Còn 1 giây nữa thôi", "Còn 2 giây nữa thôi"),
     ("Mười ba năm", "Mười hai năm"), ("Thuộc...", "Thuộc hạ...")],
)
def test_different_clear_lines_are_never_joined(first: str, second: str) -> None:
    options = CleanOptions(merge_duplicates=True, max_merge_gap_ms=1500)
    for gap in (0, 200):
        rows = [_row(1000, 2000, first), _row(2000 + gap, 4000, second)]
        assert [e.text for e in clean_subtitles_offline(rows, options).entries] == [first, second]


def test_short_number_line_is_not_junk() -> None:
    rows = [_row(0, 200, "3!", 0.98), _row(1000, 1200, "2!", 0.98), _row(2000, 2200, "7", 0.5)]
    report = clean_subtitles_offline(rows)
    assert [e.text for e in report.entries] == ["3!", "2!"]


def test_watermark_words_inside_dialogue_do_not_delete_the_line() -> None:
    rows = [
        _row(0, 1500, "Tối nay ta xem phim tại nhà"),
        _row(2000, 3500, "Em có mem nào không"),
        _row(4000, 5500, "Xem phim tại ABCPHIM.TV"),
    ]
    opts = CleanOptions(watermark_keywords=["xem phim tại", "me"])
    report = clean_subtitles_offline(rows, opts)
    assert [e.text for e in report.entries] == ["Tối nay ta xem phim tại nhà", "Em có mem nào không"]


# ---------------------------------------------------------------- one AI answer


def test_picture_ai_may_not_remove_or_replace_a_short_clear_line() -> None:
    assert not ai_change_is_safe("Báo", "", True, has_image=True, confidence=1.0)
    assert not ai_change_is_safe("Báo", "Đừng sợ", False, has_image=True, confidence=1.0)
    assert not ai_change_is_safe("10", "", True, has_image=True, confidence=0.99)
    assert ai_change_is_safe("ở", "", True, has_image=True, confidence=0.5)  # read by one reader only
    assert ai_change_is_safe("van", "Vâng", False, has_image=True, confidence=0.6)


def test_dialogue_next_to_a_watermark_is_protected() -> None:
    both = "Tập 50: Kho Báu Của Thất Phong\n[Vietsub bởi ABC.ME]"
    assert not ai_change_is_safe(both, "", True)
    assert ai_change_is_safe(both, "Tập 50: Kho Báu Của Thất Phong", False)
    assert ai_change_is_safe("[Vietsub bởi ABC.ME]", "", True)


def test_no_word_is_taken_out_of_a_clear_line() -> None:
    assert not ai_change_is_safe("Y đến rồi", "Đến rồi", False)
    assert not ai_change_is_safe("À ta biết rồi", "Ta biết rồi", False)
    assert ai_change_is_safe("Chắc là có r", "Chắc là có", False)


# ---------------------------------------------------------------- a whole AI answer


def _batch(*texts: str, conf: float = 0.99) -> list[SubtitleEntry]:
    return [_row(i * 2000, i * 2000 + 1000, t, conf) for i, t in enumerate(texts)]


def test_flags_and_ids_written_as_words_are_understood() -> None:
    got, _ = judge_ai_answers(
        _batch("p22", "n:x", "/x"),
        [{"id": "#1", "text": "Đi thôi", "drop": "false"}, {"id": 2, "text": None, "drop": "false"},
         {"id": 3, "text": "", "drop": "true"}],
        has_image=True,
    )
    assert [(v.action, v.text) for v in got] == [("edit", "Đi thôi"), ("keep", "n:x"), ("drop", "")]


def test_shifted_answers_are_thrown_away() -> None:
    rows = _batch("Tẫt cảtkọpIệ", "Ta đến rồi", "Đi thôi nào", "Ngươi là ai", "Khá lắm sư đệ", "Nhận lỗi")
    texts = [r.text for r in rows]
    shifted = [{"id": i + 1, "text": t} for i, t in enumerate(texts[1:])] + [{"id": 6, "text": "", "drop": True}]
    got, warning = judge_ai_answers(rows, shifted, has_image=True)
    assert got == [None] * 6 and warning


def test_neighbour_text_on_a_garbled_line_is_refused() -> None:
    rows = _batch("Tẫt cảtkọpIệ", "Ta đến rồi")
    got, _ = judge_ai_answers(rows, [{"id": 1, "text": "Ta đến rồi"}, {"id": 2, "text": "Ta đến rồi"}], has_image=True)
    assert got[0].action == "keep" and got[0].refused


def test_incomplete_answer_removes_nothing() -> None:
    rows = _batch("Tẫt cảtkọpIệ", "xXq p", "[Vietsub bởi ABC.ME]", "Ta đến rồi")
    got, _ = judge_ai_answers(rows, [{"id": 1, "drop": True}, {"id": 2, "drop": True}, {"id": 3, "drop": True}], True)
    assert [v and v.action for v in got] == ["keep", "keep", "drop", None]


def test_ai_does_not_invent_punctuation_for_clear_lines() -> None:
    rows = _batch("Sư phụ à", "Nhưng mà...", "Các người nhìn kìa", "Ta đi\nNgươi ở lại")
    answers = ["Sư phụ à,", "Nhưng mà", "Các ngươi nhìn kìa.", "Ta đi, Ngươi ở lại."]
    got, _ = judge_ai_answers(rows, [{"id": i + 1, "text": t} for i, t in enumerate(answers)], has_image=True)
    assert [v.text for v in got] == ["Sư phụ à", "Nhưng mà...", "Các ngươi nhìn kìa", "Ta đi\nNgươi ở lại"]


# ---------------------------------------------------------------- hostile AI, every mode


def _drop_all(rows):
    return [{"id": i + 1, "text": "", "drop": True} for i in range(len(rows))]


def _shift(rows):
    return [{"id": i + 1, "text": rows[(i + 1) % len(rows)], "drop": False} for i in range(len(rows))]


def _shift_from_the_middle(rows):
    half = len(rows) // 2
    texts = rows[:half] + rows[half + 1 :] + [""]
    return [{"id": i + 1, "text": t, "drop": not t} for i, t in enumerate(texts)]


def _rewrite(rows):
    return [{"id": i + 1, "text": f"Một câu hoàn toàn khác số {i}", "drop": False} for i in range(len(rows))]


def _too_few(rows):
    return [{"id": i + 1, "text": "", "drop": True} for i in range(len(rows) // 3)]


def _one_text_for_all(rows):
    return [{"id": i + 1, "text": rows[0], "drop": False} for i in range(len(rows))]


def _nonsense(rows):
    return [{"id": None, "text": 5}, {"text": "x"}, {"id": 999, "text": "x", "drop": True}]


HOSTILE = [_drop_all, _shift, _shift_from_the_middle, _rewrite, _too_few, _one_text_for_all, _nonsense]


@pytest.mark.parametrize("mode", ["text_only", "hybrid", "vision_all"])
@pytest.mark.parametrize("answer", HOSTILE)
def test_no_clear_line_vanishes_whatever_the_ai_answers(monkeypatch, mode, answer) -> None:
    rows = _film(_crop() if mode != "text_only" else None)
    shown: list[list[str]] = []
    real_sheet = vision.build_contact_sheet_jpeg
    by_time = [r.text for r in rows]

    def sheet(items):
        return real_sheet(items)

    def text_call(payload, *a, **k):
        return answer([p["text"] for p in payload])

    def vision_call(batch_payload, config, key_cursor, image_jpeg=None, user_prompt_override="", **k):
        n = int(user_prompt_override.split("đọc chính xác ")[1].split(" ")[0])
        start = sum(len(s) for s in shown)
        shown.append(by_time[start : start + n])
        return answer((shown[-1] + [""] * n)[:n])

    monkeypatch.setattr(vision, "build_contact_sheet_jpeg", sheet)
    monkeypatch.setattr(ai, "_call_gemini_batch", text_call)
    monkeypatch.setattr(vision, "_call_gemini_batch", vision_call)
    cfg = AICleanerConfig(api_keys=["k"], inter_batch_delay_sec=0, batch_size=12)
    rep = vision.proofread_subtitles_with_hybrid_vision(rows, cfg, mode=mode)
    kept = {(e.start_ms, e.end_ms): e.text for e in rep.entries}
    for r in rows[:-2]:
        assert ai.same_line(r.text, kept.get((r.start_ms, r.end_ms), "")), (r.text, kept.get((r.start_ms, r.end_ms)))
    # What did disappear is listed with its text
    gone = {r.text for r in rows} - set(kept.values())
    assert gone <= {c.before_text for c in rep.changes}


def test_doubtful_line_keeps_its_confidence_when_the_ai_answer_is_refused(monkeypatch) -> None:
    rows = [_row(0, 1000, "Ta đi trước một bước", 0.5, _crop())]
    monkeypatch.setattr(vision, "_call_gemini_batch", lambda *a, **k: [{"id": 1, "text": "", "drop": True}])
    rep = vision.proofread_subtitles_with_hybrid_vision(
        rows, AICleanerConfig(api_keys=["k"], inter_batch_delay_sec=0), polish_rest_with_text=False
    )
    assert [(e.text, e.confidence) for e in rep.entries] == [("Ta đi trước một bước", 0.5)]
    assert rep.changes[0].reason.startswith("Nghi ngờ")


@pytest.mark.parametrize("mode", ["hybrid", "vision_all", "text_only"])
@pytest.mark.parametrize("gap", [0, 40, 400])
@pytest.mark.parametrize("conf", [1.0, 0.99, 0.8])
def test_the_ai_may_not_join_two_equal_lines(monkeypatch, mode, gap, conf) -> None:
    line = "Muốn đi khắp tứ đại Tiên Vực"
    rows = [_row(1000, 2240, line, conf, _crop()), _row(2240 + gap, 3500, line, conf, _crop())]

    def only_the_first(*a, **k):
        return [{"id": 1, "text": line, "drop": False}, {"id": 2, "text": "", "drop": True}]

    monkeypatch.setattr(ai, "_call_gemini_batch", only_the_first)
    monkeypatch.setattr(vision, "_call_gemini_batch", only_the_first)
    cfg = AICleanerConfig(api_keys=["k"], inter_batch_delay_sec=0)
    rep = vision.proofread_subtitles_with_hybrid_vision(clean_subtitles_offline(rows).entries, cfg, mode=mode)
    assert [(e.start_ms, e.end_ms, e.text) for e in rep.entries] == [(r.start_ms, r.end_ms, line) for r in rows]


def test_certain_lines_are_not_sent_to_the_text_ai(monkeypatch) -> None:
    rows = [
        _row(0, 1000, "Ta đến rồi", 1.0, _crop()),
        _row(2000, 3000, "Các người nhìn kìa", 0.992, _crop()),
        _row(4000, 5000, "Ta đến rồi", 1.0),  # from an .srt file: nobody knows how well it was read
    ]
    sent = []

    def call(payload, *a, **k):
        sent.extend(payload)
        return [{"id": p["id"], "text": p["text"], "drop": False} for p in payload]

    monkeypatch.setattr(ai, "_call_gemini_batch", call)
    rep = ai.proofread_subtitles_with_ai(rows, AICleanerConfig(api_keys=["k"]))
    assert [p["text"] for p in sent] == ["Các người nhìn kìa", "Ta đến rồi"]
    assert sent[0]["prev"] == "Ta đến rồi"  # who speaks to whom matters for "ngươi"/"người"
    assert [e.text for e in rep.entries] == [r.text for r in rows]


# ---------------------------------------------------------------- safety net and restoring


def test_safety_net_brings_back_clear_lines_that_a_report_lost() -> None:
    rows = [_row(0, 1000, "Báo"), _row(2000, 3000, "Ta đến rồi"), _row(4000, 5000, "x_|", 0.3), _row(6000, 7000, "Đi thôi")]
    report = clean_subtitles_offline(rows)
    report.entries = [e for e in report.entries if e.text == "Ta đến rồi"]
    report.entries[0].text = "Một câu hoàn toàn khác"
    rescued = rescue_lost_lines(rows, report)
    assert [e.text for e in rescued.entries] == ["Báo", "Ta đến rồi", "Đi thôi"]
    assert [e.index for e in rescued.entries] == [1, 2, 3]
    assert any("3 câu" in w for w in rescued.warnings)


def test_safety_net_brings_back_the_second_of_two_equal_lines_that_touch() -> None:
    rows = [_row(1000, 2240, "Muốn đi khắp tứ đại Tiên Vực"), _row(2240, 3240, "Muốn đi khắp tứ đại Tiên Vực")]
    report = clean_subtitles_offline(rows)
    del report.entries[1]
    assert [(e.start_ms, e.end_ms) for e in rescue_lost_lines(rows, report).entries] == [(1000, 2240), (2240, 3240)]


def test_removed_and_joined_lines_can_be_restored() -> None:
    rows = [_row(0, 100, "_/-_", 0.4), _row(1000, 2000, "Nhận lỗi"), _row(2020, 3000, "Nhận lỗi")]
    report = clean_subtitles_offline(rows, CleanOptions(merge_duplicates=True))
    assert len(report.entries) == 1
    for change in [c for c in report.changes if c.action in ("removed", "merged")]:
        restore_change(report, change)
    assert [(e.start_ms, e.end_ms, e.text) for e in report.entries] == [(r.start_ms, r.end_ms, r.text) for r in rows]
    assert report.removed_count == report.merged_count == 0


# ---------------------------------------------------------------- dialog


@pytest.fixture
def dialog(monkeypatch):
    from PySide6.QtWidgets import QApplication

    import vsf_ui.cleaner_dialog as mod

    app = QApplication.instance() or QApplication([])
    settings: dict = {"max_merge_gap_ms": 1500, "watermark_keywords": ["vietsub bởi"]}
    monkeypatch.setattr(mod, "load_cleaner_settings", lambda: settings)
    monkeypatch.setattr(mod, "save_cleaner_settings", settings.update)
    made = []

    def make(rows, **kw):
        made.append(mod.SubtitleCleanerDialog(rows, **kw))
        return made[-1]

    yield make, settings, mod
    for d in made:
        d.close()
    assert app


def test_old_saved_gap_of_1500_ms_is_not_used_any_more(dialog) -> None:
    make, settings, _ = dialog
    d = make([_row(1000, 2000, "Nhận lỗi"), _row(2120, 3000, "Nhận lỗi")])
    d.chk_merge_dups.setChecked(True)
    d.on_run_offline()
    assert len(d.cleaned_entries) == 2
    d.spin_merge_gap.setValue(500)  # his own choice is remembered
    d.on_run_offline()
    assert len(d.cleaned_entries) == 1
    assert make([_row(0, 1, "a")]).spin_merge_gap.value() == 500


def test_dialog_lists_removed_lines_and_gives_them_back(dialog) -> None:
    make, _, _ = dialog
    d = make([_row(0, 1000, "[Vietsub bởi ABC.ME]"), _row(2000, 3000, "Ta đến rồi")])
    assert "Xóa: 1 (Watermark 1)" in d.lbl_summary.text()
    d.preview_table.selectRow(0)
    d.on_restore_selected()
    assert [e.text for e in d.cleaned_entries] == ["[Vietsub bởi ABC.ME]", "Ta đến rồi"]
    assert "Xóa: 0" in d.lbl_summary.text()


def test_worker_reports_offline_edits_and_doubts_together_with_ai_result(dialog, monkeypatch) -> None:
    _, _, mod = dialog
    monkeypatch.setattr(
        ai, "_call_gemini_batch", lambda payload, *a, **k: [{"id": p["id"], "text": p["text"]} for p in payload]
    )
    rows = [_row(0, 1000, "Tập 2\n[Vietsub bởi ABC.ME]"), _row(2000, 3000, "/x", 0.4), _row(4000, 5000, "Ta đến rồi")]
    got = []
    w = mod.AICleanerWorker(rows, AICleanerConfig(api_keys=["k"]), CleanOptions(), ai_mode="text_only")
    w.completed.connect(got.append)
    w.failed.connect(lambda m: pytest.fail(m))
    w.run()
    changes = {c.start_ms: c for c in got[0].changes}
    assert changes[0].action == "edited" and "Vietsub" in changes[0].before_text
    assert changes[2000].reason.startswith("Nghi ngờ")


def test_closing_with_escape_stops_a_running_ai(dialog, monkeypatch) -> None:
    import time

    make, _, mod = dialog

    def slow(payload, *a, should_cancel=None, **k):
        while not should_cancel():
            time.sleep(0.01)
        raise RuntimeError("cancelled")

    monkeypatch.setattr(ai, "_call_gemini_batch", slow)
    d = make([_row(0, 1000, "Ta đến rồi")])
    d._stored_keys_raw = "k"
    d.combo_ai_mode.setCurrentIndex(d.combo_ai_mode.findData("text_only"))
    d.on_run_ai()
    worker = d._ai_worker
    d.reject()
    assert worker.isFinished()

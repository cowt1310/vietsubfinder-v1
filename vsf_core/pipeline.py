"""End-to-end streaming hardsub extraction, deduplication, and SRT generation pipeline."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
import queue
import re
import threading
from typing import Callable, Iterator
import cv2
import numpy as np

from vsf_core import workload
from vsf_core.cleaner import (
    CLEAR_CONFIDENCE,
    DASHES,
    is_piece_of,
    strip_vietnamese_accents,
    vietnamese_cleanliness_score,
)
from vsf_core.detector import apply_kmeans_text_filter, iter_subtitle_segments
from vsf_core.models import CandidateSegment, ScanConfig, SubtitleEntry, ms_to_srt_timestamp
from vsf_core.ocr_engine import SubtitleOCREngine
from vsf_core.original_detector import iter_original_segments
from vsf_core.stable_reader import LineRead, join_lines, rows_of
from vsf_core.static_overlay import StaticOverlay, learn_static_overlay
from vsf_core.subtitle_layout import SubtitleLayout
from vsf_core.vi_spelling import unknown_words
from vsf_core.vision_cleaner import encode_crop_jpeg


SURE_CHINESE = 0.8  # signs read with less confidence are often other ones
APPEARING_MS = 400  # a line that is drawn from left to right is complete by then
LONGEST_LINE_MS = 30_000  # what stays on screen longer beside changing lines is no subtitle that others should wait for
_NORM_RE = re.compile(r"[\s\W_]+", flags=re.UNICODE)


def _save_image_unicode_safe(img_path: Path, bgr_img) -> None:
    """Write BGR numpy image to disk safely even when Windows path has Vietnamese/CJK Unicode."""
    # JPEG q90 is ~7x smaller than PNG for colour subtitle crops (~42 KB vs ~295 KB) and still OCRs fine
    ok, encoded = cv2.imencode(".jpg", bgr_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        img_path.write_bytes(encoded.tobytes())


def normalize_for_compare(text: str) -> str:
    """Strip whitespace and punctuation to compare two OCR strings robustly."""
    compact = _NORM_RE.sub("", text.lower())
    return compact if compact else text.strip().lower()


def are_texts_equivalent(text_a: str, text_b: str, threshold: float = 0.85) -> bool:
    """Return True if two subtitle strings represent the same spoken line (with minor OCR jitter)."""
    na = normalize_for_compare(text_a)
    nb = normalize_for_compare(text_b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) <= 2:
        return False
    na_ascii = strip_vietnamese_accents(na)
    nb_ascii = strip_vietnamese_accents(nb)
    if min(len(na_ascii), len(nb_ascii)) >= 4 and na_ascii == nb_ascii:
        return True
    # Preserve two distinct clean multi-word sentences where one adds/removes a whole word
    # (e.g. "Chàng ấy thế nào rồi?" vs "Giờ chàng ấy thế nào rồi?").
    words_a = text_a.strip().split()
    words_b = text_b.strip().split()
    if (
        len(words_a) >= 3
        and len(words_b) >= 3
        and len(words_a) != len(words_b)
        and abs(len(na_ascii) - len(nb_ascii)) >= 2
        and vietnamese_cleanliness_score(text_a) >= 0.90
        and vietnamese_cleanliness_score(text_b) >= 0.90
    ):
        return False
    return SequenceMatcher(None, na, nb).ratio() >= threshold


def _grows_into(entry: SubtitleEntry, text: str) -> bool:
    """Whether the entry is only the first moment of a line that appears from left to right."""
    if entry.end_ms - entry.start_ms > APPEARING_MS:
        return False
    first, full = (strip_vietnamese_accents(normalize_for_compare(t)) for t in (entry.text, text))
    return len(first) >= 3 and full.startswith(first)


def _same_line(entry: SubtitleEntry, piece: SubtitleEntry) -> bool:
    """Whether the words can be those of one line, read twice."""
    return are_texts_equivalent(entry.text, piece.text) or _grows_into(entry, piece.text) or is_piece_of(entry, piece)


def _line_joined_or_left(text_a: str, text_b: str) -> bool:
    """Whether one has a line of real words more: next to a long line, a short answer hardly changes the text."""
    fewer, more = sorted((text_a.splitlines(), text_b.splitlines()), key=len)
    if len(fewer) == len(more) or normalize_for_compare(text_a) == normalize_for_compare(text_b):
        return False
    new = [line for line in more if not any(are_texts_equivalent(line, known) for known in fewer)]
    return any(unknown_words(line) == 0 for line in new)


def _something_else_said(before: list[LineRead], now: list[LineRead]) -> bool:
    """Whether the Chinese lines shown with two equal translations differ: then each is a subtitle of its own."""
    return bool(before and now) and not any(_can_be_one_line(a, b) for a in before for b in now)


def _same_chinese(before: list[LineRead], now: list[LineRead]) -> bool:
    """Whether nothing joined or left the Chinese lines: two rows above one of them are a single sentence."""
    return len(before) == len(now) > 0 and all(any(_can_be_one_line(a, b) for b in now) for a in before)


def _can_be_one_line(a: LineRead, b: LineRead) -> bool:
    """Whether two Chinese readings can be the same line, of which a bright scene may hide a part."""
    shared = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
    if shared < 0.5 * min(a.box[2] - a.box[0], b.box[2] - b.box[0]):
        return True  # one part of a line, and another
    same = sum(m.size for m in SequenceMatcher(None, a.text, b.text, autojunk=False).get_matching_blocks())
    return same > 0.5 * min(len(a.text), len(b.text))


def merge_consecutive_subtitles(
    entries: list[SubtitleEntry],
    max_gap_ms: int = 450,
) -> list[SubtitleEntry]:
    """Merge consecutive subtitle entries that have equivalent text and small time gap."""
    if not entries:
        return []

    merged: list[SubtitleEntry] = []
    for item in entries:
        if not merged:
            merged.append(
                SubtitleEntry(
                    index=1,
                    start_ms=item.start_ms,
                    end_ms=item.end_ms,
                    text=item.text,
                    confidence=item.confidence,
                )
            )
            continue

        prev = merged[-1]
        gap = item.start_ms - prev.end_ms
        if gap <= max_gap_ms and are_texts_equivalent(prev.text, item.text):
            prev.end_ms = max(prev.end_ms, item.end_ms)
            if item.confidence > prev.confidence:
                prev.text = item.text
                prev.confidence = item.confidence
        else:
            merged.append(
                SubtitleEntry(
                    index=len(merged) + 1,
                    start_ms=item.start_ms,
                    end_ms=item.end_ms,
                    text=item.text,
                    confidence=item.confidence,
                )
            )
    return merged


def _ocr_quality_score(text: str, conf: float, language: str) -> float:
    """Rank two OCR reads of the same crop so cleaner Vietnamese beats noisy gibberish."""
    cleaned = text.strip()
    if not cleaned:
        return 0.0
    if language == "vi":
        cleanliness = vietnamese_cleanliness_score(cleaned)
        # Mild bonus for multi-character real words over 1-2 char artifacts like "-p" or '"'
        len_bonus = 0.08 if len(cleaned) >= 4 else 0.0
        return (conf * (0.35 + 0.65 * cleanliness)) + len_bonus
    return conf


def _is_degraded_read(text: str, conf: float, language: str) -> bool:
    return conf < 0.80 or len(text.strip()) <= 2 or (language == "vi" and vietnamese_cleanliness_score(text) < 0.65)


def _ocr_frame(
    engine: SubtitleOCREngine, config: ScanConfig, primary_img: np.ndarray, raw_img: np.ndarray | None
) -> tuple[str, float]:
    """OCR one frame, with the complementary Raw <-> K-Means fallback on failed or degraded reads."""
    text, conf = engine.recognize_crop(primary_img, min_confidence=config.min_ocr_confidence)
    if raw_img is None:
        return text, conf
    degraded = bool(text) and _is_degraded_read(text, conf, config.language)
    alt_img = None
    if config.use_kmeans_filter:
        if (not text) or degraded:
            alt_img = raw_img
    elif degraded or ((not text) and _has_outlined_subtitle_signature(raw_img)):
        alt_img = apply_kmeans_text_filter(raw_img, config.kmeans_clusters)
    if alt_img is not None:
        alt_text, alt_conf = engine.recognize_crop(alt_img, min_confidence=config.min_ocr_confidence)
        if _ocr_quality_score(alt_text, alt_conf, config.language) > _ocr_quality_score(text, conf, config.language):
            return alt_text, alt_conf
    return text, conf


def _has_outlined_subtitle_signature(bgr_crop: np.ndarray) -> bool:
    """
    Scale- and height-invariant check (~0.1ms): bright white or saturated colored glyph core
    directly bordered by a dark outline/box in the center band. Normalized to <=960px width
    and single-row area so 480p/720p/1080p/4K and tall 2-line ROIs behave consistently.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return False
    h, w = bgr_crop.shape[:2]
    band = bgr_crop[int(0.08 * h) : int(0.94 * h), int(0.15 * w) : int(0.85 * w)]
    if band.size == 0:
        return False
    bh, bw = band.shape[:2]
    if bw > 960:
        scale = 960.0 / float(bw)
        band = cv2.resize(band, (960, max(12, int(round(bh * scale)))), interpolation=cv2.INTER_AREA)
        bh, bw = band.shape[:2]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    v_chan = np.max(band, axis=2)
    bright = ((gray >= 210) | (v_chan >= 215)).astype(np.uint8)
    row_area = float(bw * max(12, int(round(bw * 0.065))))
    min_px = max(18, int(round(0.0014 * row_area)))
    bright_px = int(np.count_nonzero(bright))
    bright_ratio = float(bright_px) / float(gray.size)
    if bright_px < min_px or bright_ratio > 0.45:
        return False
    dark = gray <= 95
    ring = cv2.dilate(bright, np.ones((5, 5), np.uint8)) > 0
    contact_px = int(np.count_nonzero(ring & dark))
    return contact_px >= max(15, int(round(0.0011 * row_area)))


def _iter_in_background(source: Iterator, stop: threading.Event, maxsize: int = 32) -> Iterator:
    """
    Drain `source` on a worker thread so video decode/detection overlaps with OCR on the caller.
    Order and items are unchanged; an exception in `source` is re-raised here.
    """
    buf: queue.Queue = queue.Queue(maxsize=maxsize)
    done = object()

    def produce() -> None:
        try:
            for item in source:
                while not stop.is_set():
                    try:
                        buf.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            buf.put(done)
        except BaseException as exc:  # forwarded to the consumer
            buf.put(exc)

    worker = threading.Thread(target=produce, name="vsf-detector", daemon=True)
    worker.start()
    try:
        while True:
            item = buf.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        worker.join(timeout=5.0)


@dataclass(slots=True)
class _CueRead:
    """What was read in one segment: the text, the Chinese lines, and the picture for the table and the AI."""

    text: str
    confidence: float
    lines: list[LineRead] = field(default_factory=list)  # those that make up the text, as far as their places are known
    chinese: list[LineRead] = field(default_factory=list)
    picture: np.ndarray | None = None
    above: int = 0  # rows of `picture` that lie above the region


def _whole_picture(seg: CandidateSegment, lines: list[LineRead]) -> tuple[np.ndarray, int]:
    """
    The colour crop of the segment, higher where the top line of the subtitle reaches over the region's edge: the
    reader looks there too (`above_bgr`), and an AI that does not see the accents makes a right line wrong.
    Gives the picture and how many of its rows lie above the region.
    """
    raw = _raw_crop(seg)
    if seg.above_bgr is None or not lines:
        return raw, 0
    _, top, _, bottom = min((line.box for line in lines), key=lambda box: box[1])
    above = min(round(0.3 * (bottom - top)) - top, len(seg.above_bgr[0]))
    return (np.vstack([seg.above_bgr[0][-above:], raw]), above) if above > 0 else (raw, 0)


@dataclass(slots=True)
class _Shown:
    """A subtitle that may still be on screen."""

    entry: SubtitleEntry
    read: _CueRead  # where its text comes from
    rows: list[LineRead]
    longest_ms: int  # how long the piece with this reading was on screen
    frame: np.ndarray  # of its first piece, for the folder of pictures

    def last_until(self, end_ms: int) -> None:
        self.entry.end_ms = max(self.entry.end_ms, end_ms)

    def reads_worse_than(self, text: str, confidence: float, shown_ms: int, language: str) -> bool:
        """A picture made of more frames shows the letters more cleanly."""
        old = self.entry
        return (not _is_degraded_read(text, confidence, language), shown_ms) > (
            not _is_degraded_read(old.text, old.confidence, language),
            self.longest_ms,
        )

    def take(self, read: _CueRead, rows: list[LineRead], shown_ms: int) -> None:
        self.read, self.rows, self.longest_ms = read, rows, shown_ms

    def keep_only(self, rows: list[LineRead]) -> None:
        """The other rows are a subtitle of their own: text and picture show just these."""
        self.rows = rows
        texts = [row.text for row in rows]
        if sum(text.startswith(DASHES) for text in texts) == 1 and texts[0].startswith(DASHES):
            texts[0] = texts[0].lstrip("".join(DASHES) + " ")  # it told the two speakers apart
        self.entry.text = "\n".join(texts)
        self.entry.confidence = min(row.confidence for row in rows)
        if self.read.picture is not None:
            top, bottom = min(row.box[1] for row in rows), max(row.box[3] for row in rows)
            margin = round(0.3 * min(row.box[3] - row.box[1] for row in rows))
            first, end = top - margin, bottom + margin
            for _, y1, _, y2 in (line.box for line in self.read.lines + self.read.chinese):
                if y1 + y2 < 2 * top:  # the line above; the boxes of two lines may overlap a little
                    first = max(first, (y2 + top) // 2)
                elif y1 + y2 > 2 * bottom:
                    end = min(end, (y1 + bottom) // 2)
            above = self.read.above
            self.entry.crop_jpeg = encode_crop_jpeg(self.read.picture[max(0, first + above) : max(0, end + above)])

    def speakers(self) -> list[_Shown]:
        """Dashes stand before what two people say at once: each line is a subtitle, at the same time."""
        starts = [i for i, row in enumerate(self.rows) if row.text.startswith(DASHES)]
        if len(self.rows) < 2 or not starts:
            return [self]
        if starts == [0]:
            if len(self.rows) > 2:
                return [self]  # nobody knows where the second one begins
            starts = [1]  # its dash was not read
        cuts = [0, *(i for i in starts if i), len(self.rows)]
        parts = [replace(self, entry=replace(self.entry)) for _ in cuts[1:]]
        for part, first, end in zip(parts, cuts, cuts[1:]):
            part.keep_only(self.rows[first:end])
        return parts


def _same_row(old: _Shown, row: LineRead, piece: SubtitleEntry, now: LineRead) -> bool:
    """Whether `now`, a row of `piece`, is the row of `old` that has stayed at its place."""
    shared = min(row.box[3], now.box[3]) - max(row.box[1], now.box[1])
    if shared < 0.5 * min(row.box[3] - row.box[1], now.box[3] - now.box[1]):
        return False
    before = SubtitleEntry(0, old.entry.start_ms, old.entry.end_ms, row.text, row.confidence)
    return _same_line(before, SubtitleEntry(0, piece.start_ms, piece.end_ms, now.text, now.confidence))


def _rows_apart(shown: list[_Shown], now: _Shown, language: str) -> list[_Shown] | None:
    """
    `now` has rows of `shown` and others: two people speak, and each line lasts as long as it is on screen itself.
    Gives what is on screen now, each with its own beginning, or None where this is not so.
    """
    piece, fresh = now.entry, list(now.rows)
    stayed: list[tuple[_Shown, list[tuple[LineRead, LineRead]]]] = []
    for old in shown:
        pairs = []
        for row in old.rows if piece.end_ms - old.entry.start_ms <= LONGEST_LINE_MS else []:
            same = next((new for new in fresh if _same_row(old, row, piece, new)), None)
            if same is not None:
                fresh.remove(same)
                pairs.append((row, same))
        stayed.append((old, pairs))
    gone = [row for old, pairs in stayed for row in old.rows if not any(row is before for before, _ in pairs)]
    if not any(pairs for _, pairs in stayed):
        return None
    if any(unknown_words(row.text) or row.confidence < CLEAR_CONFIDENCE for row in gone + fresh):
        return None  # maybe the same row, read badly over a bright scene
    result = []
    for old, pairs in stayed:
        if not pairs:
            continue
        kept = [before for before, _ in pairs]
        if len(kept) < len(old.rows):
            stays = replace(old, entry=replace(old.entry), rows=kept)
            old.keep_only([row for row in old.rows if not any(row is k for k in kept)])
            old = stays
        rows = [new for _, new in pairs]
        text = "\n".join(row.text for row in rows)
        old.keep_only(kept)
        if old.reads_worse_than(text, min(r.confidence for r in rows), now.longest_ms, language):
            old.take(now.read, rows, now.longest_ms)
            old.keep_only(rows)
        old.last_until(piece.end_ms)
        result.append(old)
    if fresh:
        now.keep_only(fresh)
        result.append(now)
    return result


def _read_in_parallel(
    engine: SubtitleOCREngine,
    segments: Iterator[CandidateSegment],
    overlay: Future[StaticOverlay | None],
    config: ScanConfig,
) -> Iterator[tuple[CandidateSegment, _CueRead]]:
    """
    Read cues on several threads, each with single-threaded recognizers; the order stays the same.
    `overlay` is known as soon as the first cue arrives.
    """
    workers = workload.worker_count()
    pool = ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="vsf-read", initializer=lambda: workload.lower_thread_priority()
    )
    waiting: deque[tuple[CandidateSegment, Future[list[LineRead]]]] = deque()
    layout = SubtitleLayout()

    def oldest() -> tuple[CandidateSegment, _CueRead]:
        seg, job = waiting.popleft()
        lines = job.result()
        chosen = layout.select([line for line in lines if not line.foreign])
        chinese = [line for line in lines if line.foreign and line.confidence >= SURE_CHINESE]
        return seg, _CueRead(*join_lines(chosen), chosen, chinese, *_whole_picture(seg, chosen))

    learned = False
    cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the readers already share the cores among them
    try:
        for seg in segments:
            if not learned:
                found = overlay.result()
                engine.learn_overlays(found.picture if found is not None else None)
                learned = True
            job = pool.submit(
                engine.read_cue,
                seg.raw_crop_bgr,
                seg.darkest_crop_bgr,
                config.min_ocr_confidence,
                seg.above_bgr,
                seg.letters,
                seg.letters_above,
            )
            waiting.append((seg, job))
            while waiting and (waiting[0][1].done() or len(waiting) > 2 * workers):
                yield oldest()
        while waiting:
            yield oldest()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        cv2.setNumThreads(cv_threads)


def _raw_crop(seg: CandidateSegment) -> np.ndarray:
    return seg.raw_crop_bgr if seg.raw_crop_bgr is not None else seg.frame_crop_bgr


def _read_frames(engine: SubtitleOCREngine, config: ScanConfig, seg: CandidateSegment) -> _CueRead:
    """
    One frame of a cue can read as garbage while its neighbours read cleanly: tries other frames of the same cue
    until a clean read appears.
    """
    picture = _raw_crop(seg)
    text, conf = _ocr_frame(engine, config, seg.frame_crop_bgr, picture)
    for alt_raw in seg.alt_raw_crops:
        if text and not _is_degraded_read(text, conf, config.language):
            break
        alt_primary = apply_kmeans_text_filter(alt_raw, config.kmeans_clusters) if config.use_kmeans_filter else alt_raw
        alt_text, alt_conf = _ocr_frame(engine, config, alt_primary, alt_raw)
        if _ocr_quality_score(alt_text, alt_conf, config.language) > _ocr_quality_score(text, conf, config.language):
            text, conf, picture = alt_text, alt_conf, alt_raw
    return _CueRead(text, conf, picture=picture)


def run_extraction_pipeline(
    video_path: str | Path,
    config: ScanConfig,
    ocr_engine: SubtitleOCREngine | None = None,
    on_progress: Callable[[float, float], None] | None = None,
    on_entry_added: Callable[[SubtitleEntry], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[SubtitleEntry]:
    """
    Run streaming hardsub detection + OCR on video_path.

    Callbacks:
      - on_progress(percent_0_to_100, current_fps)
      - on_entry_added(subtitle_entry), in order of time, once nothing about the entry changes any more
      - should_cancel() -> bool
    """
    detectors = {"default": iter_subtitle_segments, "original": iter_original_segments}
    if config.detector not in detectors:
        raise ValueError(f"Unknown detector: {config.detector!r}")

    engine = ocr_engine or SubtitleOCREngine(
        language=config.language,
        prefer_gpu=config.prefer_gpu,
    )

    save_dir: Path | None = None
    if config.save_images_dir:
        save_dir = Path(config.save_images_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    results: list[SubtitleEntry] = []
    img_counter = 0

    def handle_detector_progress(done_ms: int, total_ms: int, fps: float) -> None:
        if on_progress:
            pct = min(100.0, max(0.0, (done_ms / max(1, total_ms)) * 100.0))
            on_progress(pct, fps)

    stop_detector = threading.Event()

    def detector_should_cancel() -> bool:
        return stop_detector.is_set() or bool(should_cancel and should_cancel())

    original = config.detector == "original"
    read_stable_cues = config.language == "vi" and original
    scan_config = config
    if read_stable_cues and save_dir is None:
        scan_config = replace(config, use_kmeans_filter=False)  # the filtered image would only be saved, never read
    overlay: Future[StaticOverlay | None] = Future()

    def detect() -> Iterator[CandidateSegment]:
        options = {}
        if config.detector == "original":  # its scan needs the picture without the permanent watermark
            overlay.set_result(learn_static_overlay(video_path, config, detector_should_cancel))
            options["overlay"] = overlay.result()
        yield from detectors[config.detector](
            video_path=video_path,
            config=scan_config,
            progress_cb=handle_detector_progress,
            should_cancel=detector_should_cancel,
            **options,
        )

    segments = _iter_in_background(detect(), stop_detector)
    reads: Iterator[tuple[CandidateSegment, _CueRead | None]] = ((seg, None) for seg in segments)
    if read_stable_cues:
        reads = _read_in_parallel(engine, segments, overlay, config)
    unbroken = True  # detector "original": the letters of the last entry have stayed on screen until this segment
    chinese: list[LineRead] = []  # detector "original": last seen below the last entry
    shown: list[_Shown] = []  # the last segment with text; more than one where two people speak at once
    waiting: list[_Shown] = []  # these and what began after them, in order of time

    def hand_over(on_screen: list[_Shown]) -> None:
        """Give away the entries that are complete: none that is on screen began before them."""
        while waiting and not any(waiting[0] is s for s in on_screen):
            for done in waiting.pop(0).speakers():
                done.entry.index = len(results) + 1
                results.append(done.entry)
                if save_dir is not None:
                    ts_tag = "__".join(
                        ms_to_srt_timestamp(ms).replace(":", "_").replace(",", "_")
                        for ms in (done.entry.start_ms, done.entry.end_ms)
                    )
                    _save_image_unicode_safe(save_dir / f"sub_{done.entry.index:04d}_{ts_tag}.jpg", done.frame)
                if on_entry_added:
                    on_entry_added(done.entry)

    try:
        for seg, cue_read in reads:
            if should_cancel and should_cancel():
                break
            unbroken = unbroken and seg.continues
            if config.language == "images_only":
                img_counter += 1
                cue_read = _CueRead(f"[Sub_{img_counter:04d}]", 1.0, picture=_raw_crop(seg))
            elif cue_read is None:
                cue_read = _read_frames(engine, config, seg)
            if not cue_read.text:
                continue
            shown_ms = seg.end_ms - seg.start_ms
            entry = SubtitleEntry(0, seg.start_ms, seg.end_ms, cue_read.text, cue_read.confidence)
            entry.crop_jpeg = encode_crop_jpeg(cue_read.picture)
            now = _Shown(entry, cue_read, rows_of(cue_read.lines), shown_ms, seg.frame_crop_bgr)
            last = shown[0] if len(shown) == 1 and config.language != "images_only" else None

            if original:  # its rules find the exact frames, so a short gap means that the line was really shown twice
                stays = unbroken and bool(shown) and not _something_else_said(chinese, cue_read.chinese)
                joins = last is not None and stays and _same_line(last.entry, entry)
                joins = joins and not _line_joined_or_left(last.entry.text, entry.text)
                better = joins and last.reads_worse_than(entry.text, entry.confidence, shown_ms, config.language)
            else:
                stays = False
                joins = last is not None and seg.start_ms - last.entry.end_ms <= config.merge_gap_ms
                joins = joins and are_texts_equivalent(last.entry.text, entry.text)
                better = joins and _ocr_quality_score(entry.text, entry.confidence, config.language) > _ocr_quality_score(
                    last.entry.text, last.entry.confidence, config.language
                )

            together = None
            if joins:
                last.last_until(seg.end_ms)
                if better:
                    last.take(cue_read, now.rows, shown_ms)
                    last.entry.text, last.entry.confidence = entry.text, entry.confidence
                if better or last.entry.crop_jpeg is None:
                    last.entry.crop_jpeg = entry.crop_jpeg or last.entry.crop_jpeg
            else:
                if stays and not _same_chinese(chinese, cue_read.chinese):
                    together = _rows_apart(shown, now, config.language)
                shown = together or [now]
                waiting += [s for s in shown if not any(s is w for w in waiting)]
                waiting.sort(key=lambda s: s.entry.start_ms)
                hand_over(shown)
            chinese = cue_read.chinese or (chinese if joins or together else [])
            unbroken = True
    finally:
        hand_over([])  # also what was read before an error
    return results

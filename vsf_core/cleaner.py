"""Offline smart subtitle cleaner: Vietnamese phonology gibberish filter, watermark removal, and fuzzy merging."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
import re
import unicodedata

from vsf_core.models import SubtitleEntry

# Generic fansub/watermark phrases only; site-specific domains belong in user-editable CleanOptions/settings
DEFAULT_WATERMARK_KEYWORDS: tuple[str, ...] = (
    "vietsub bởi",
    "vietsub duy nhất",
    "subteam",
    "xem phim tại",
)


@dataclass(slots=True)
class CleanOptions:
    """User-configurable options for the offline subtitle cleaner."""

    remove_watermarks: bool = True
    watermark_keywords: list[str] = field(default_factory=lambda: list(DEFAULT_WATERMARK_KEYWORDS))
    remove_gibberish: bool = True
    min_cleanliness_score: float = 0.38
    min_preserve_gibberish_ms: int = 250  # Never auto-delete >=250ms cues purely for OCR gibberish
    preserve_gibberish_for_vision: bool = False
    strip_noise_chars: bool = True
    # Off: the scan already joins what it cut in two (it sees whether the letters stayed on screen). Two equal
    # lines that are left were said one after the other, and each needs its own time.
    merge_duplicates: bool = False
    # One frame at 24 fps, for the subtitles of other programs that cut a line in pieces
    max_merge_gap_ms: int = 60
    merge_similarity: float = 0.72


@dataclass(slots=True)
class CleanChange:
    """One recorded cleaning decision for UI diff preview."""

    action: str  # "keep" | "removed" | "merged" | "edited"
    start_ms: int
    end_ms: int
    before_text: str
    after_text: str
    reason: str = ""
    sources: list[SubtitleEntry] = field(default_factory=list)  # what restore_change() puts back


@dataclass(slots=True)
class CleanReport:
    """Result bundle returned by both offline cleaner and AI proofreader."""

    entries: list[SubtitleEntry]
    changes: list[CleanChange]
    removed_count: int = 0
    merged_count: int = 0
    edited_count: int = 0
    kept_count: int = 0
    warnings: list[str] = field(default_factory=list)
    used_model: str = ""


_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
_NOISE_SYMBOL_RE = re.compile(r"[`~@#$%^&*_=+|\\<>]")
CLEAR_CONFIDENCE = 0.85  # below it only one reader could read the line, or none could read it well
WATERMARK_REASON = "Watermark"
DASHES = ("-", "–", "—")  # before a line: two people speak at once
DOUBT = "Nghi ngờ"  # reasons that start with this are shown in the preview although the line stays
_WORD_STRIP_PUNCT = "\"'“”‘’.,?!:;()[]{}…—–-/"

# Exact Vietnamese syllable phonology on accent-stripped lowercase ASCII
_VI_NUCLEI = (
    "ieu|oai|oay|oeo|uai|uao|uay|uoi|uou|uya|uye|uyu|yeu|"
    "ai|ao|au|ay|eo|eu|ia|ie|iu|oa|oe|oi|oo|ua|ue|ui|uo|uu|uy|ya|ye|"
    "a|e|i|o|u|y"
)
_VI_SYLLABLE_RE = re.compile(
    rf"^(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnpqrstvx])?(?:{_VI_NUCLEI})(?:ch|ng|nh|[cmnpt])?$"
)
# Impossible Vietnamese vowel combinations with horn/breve/circumflex (e.g. "ưe" in "Đứe", "ưấ" in "gưất")
# Preserves valid Vietnamese diphthongs "ưa" (nửa, lửa, Hứa), "ơi" (người, trời, với, mới), "ưu" (cứu).
_BAD_VI_VOWEL_RE = re.compile(
    r"[ưừứửữự][eèéẻẽẹêềếểễệâầấẩẫậăằắẳẵặ]|[ăằắẳẵặ][aeiouy]|[ơờớởỡợ][aeouy]"
)


def strip_vietnamese_accents(text: str) -> str:
    """Convert Vietnamese text into plain ASCII letters (Đ/đ -> D/d, strip combining tone marks)."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _has_internal_mixed_case(word: str) -> bool:
    """Detect OCR artifacts like 'TrẦn', 'yVữa', 'VêO', 'đẾ', 'tkọpIệ', 'VậM'."""
    letters = [ch for ch in word if ch.isalpha()]
    if len(letters) < 2:
        return False
    # All lowercase, all uppercase, or Title Case (first upper, rest lower) are normal
    if all(ch.islower() for ch in letters):
        return False
    if all(ch.isupper() for ch in letters):
        return False
    if letters[0].isupper() and all(ch.islower() for ch in letters[1:]):
        return False
    return True


def is_valid_vietnamese_syllable(raw_token: str) -> bool:
    """Check whether a single token is a plausible Vietnamese syllable or clean number."""
    tok = raw_token.strip(_WORD_STRIP_PUNCT)
    if not tok:
        return False
    if tok.isdigit():
        return True
    if _NOISE_SYMBOL_RE.search(tok):
        return False
    if _has_internal_mixed_case(tok):
        return False
    # Digits mixed inside letters (e.g. "raichoong4sh") are OCR noise
    if any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
        return False
    # Reject punctuation stuck mid-word (e.g. "họp/ệ", "s.a")
    if any(not ch.isalpha() for ch in tok):
        return False

    low = tok.lower()
    if _BAD_VI_VOWEL_RE.search(low):
        return False

    ascii_low = strip_vietnamese_accents(low)
    return bool(_VI_SYLLABLE_RE.match(ascii_low))


def _is_glued_vietnamese_word(raw_token: str) -> bool:
    """
    Detect 2+ valid Vietnamese syllables glued together because OCR dropped spaces
    (e.g. 'Thấysao?', 'Độngycólện', 'đổituyển', 'ôngmộtcở').
    Strictly rejects mixed-case OCR glitches, digits, symbols, and impossible vowels.
    """
    tok = raw_token.strip(_WORD_STRIP_PUNCT)
    if len(tok) < 4 or len(tok) > 26:
        return False
    if _NOISE_SYMBOL_RE.search(tok) or _has_internal_mixed_case(tok):
        return False
    if any(not ch.isalpha() for ch in tok):
        return False
    low = tok.lower()
    if _BAD_VI_VOWEL_RE.search(low):
        return False

    ascii_low = strip_vietnamese_accents(low)
    n = len(ascii_low)
    # DP: can ascii_low be segmented into >= 2 valid Vietnamese syllables?
    dp = [False] * (n + 1)
    dp[0] = True
    for i in range(1, n + 1):
        start = max(0, i - 7)  # longest Vietnamese syllable is 7 chars (e.g. "nghieng")
        for j in range(start, i):
            if dp[j] and _VI_SYLLABLE_RE.match(ascii_low[j:i]):
                dp[i] = True
                break
    return dp[n]


def vietnamese_cleanliness_score(text: str) -> float:
    """
    Score how clean and linguistically plausible a subtitle line is in [0.0 .. 1.0].

    - Pure symbol/punctuation garbage (e.g. '_/-_') -> 0.0
    - Heavy OCR gibberish with mixed case & invalid syllables -> < 0.38
    - Clean natural Vietnamese / CJK / English dialogue -> >= 0.70
    """
    stripped = text.strip()
    if not stripped:
        return 0.0

    # If the subtitle is primarily CJK (Chinese/Japanese/Korean), evaluate CJK/alnum cleanliness
    cjk_count = len(_CJK_RE.findall(stripped))
    non_space = [ch for ch in stripped if not ch.isspace()]
    if not non_space:
        return 0.0

    if cjk_count >= max(2, int(0.35 * len(non_space))):
        noise_cnt = len(_NOISE_SYMBOL_RE.findall(stripped))
        valid_cnt = sum(1 for ch in non_space if ch.isalnum() or ch in "，。？！、,.?!:;()[]\"'—…-")
        return max(0.0, min(1.0, (valid_cnt / len(non_space)) - (noise_cnt / len(non_space)) * 1.5))

    alpha_count = sum(1 for ch in non_space if ch.isalpha())
    if alpha_count == 0:
        return 0.0

    tokens = [t for t in re.split(r"\s+", stripped) if t.strip(_WORD_STRIP_PUNCT)]
    if not tokens:
        return 0.0

    valid_tokens = 0.0
    mixed_case_tokens = 0
    noise_tokens = 0
    all_caps_tokens = 0

    for tok in tokens:
        core = tok.strip(_WORD_STRIP_PUNCT)
        if _NOISE_SYMBOL_RE.search(tok):
            noise_tokens += 1
        if _has_internal_mixed_case(core):
            mixed_case_tokens += 1
        if len(core) >= 2 and core.isalpha() and core.isupper():
            all_caps_tokens += 1

        if is_valid_vietnamese_syllable(tok):
            valid_tokens += 1.0
        elif _is_glued_vietnamese_word(tok):
            # Real Vietnamese syllables missing a space (e.g. "Thấysao?") — preserve for AI spacing!
            valid_tokens += 0.72
        elif (
            len(core) >= 2
            and core.isascii()
            and core.isalpha()
            and not _has_internal_mixed_case(core)
            and len(core) <= 14
        ):
            # Clean ASCII English loanword (e.g. "Vietsub", "Video", "OK") gets partial credit
            # unless the whole line is shouting gibberish ALL CAPS. Single stray consonants
            # (e.g. "/x", "n:") must NOT receive English credit (valid 1-letter vowels are
            # already accepted by is_valid_vietnamese_syllable above).
            valid_tokens += 0.35 if core.isupper() and len(core) >= 3 else 0.70

    word_ratio = valid_tokens / float(len(tokens))
    noise_char_ratio = len(_NOISE_SYMBOL_RE.findall(stripped)) / float(len(non_space))
    mixed_ratio = mixed_case_tokens / float(len(tokens))

    score = word_ratio
    score -= mixed_ratio * 0.55
    score -= (noise_tokens / float(len(tokens))) * 0.45
    score -= noise_char_ratio * 1.2
    # Heavy penalty if most tokens are ALL-CAPS nonsense (e.g. "VêO GỐN COG SHU đẾ")
    if len(tokens) >= 3 and (all_caps_tokens / float(len(tokens))) >= 0.5 and word_ratio < 0.65:
        score -= 0.25

    return max(0.0, min(1.0, score))


def is_number_line(text: str) -> bool:
    """A line of numbers only ("3!", "10"), such as a countdown."""
    words = [w.strip(_WORD_STRIP_PUNCT) for w in text.split()]
    return any(words) and all(w.isdigit() for w in words if w)


def read_clearly(text: str, confidence: float) -> bool:
    """True for a line that the readers were sure of and that makes sense: no filter and no AI may lose it."""
    if confidence < CLEAR_CONFIDENCE:
        return False
    return is_number_line(text) or vietnamese_cleanliness_score(text) >= 0.65


def clean_surface_noise(text: str) -> str:
    """Remove stray leading/trailing OCR punctuation and stray dashes/colons wedged inside sentences."""
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Strip stray leading slash/underscore/pipe/quote noise
        line = re.sub(r'^[\s_/|\\*=`~]+', "", line)
        # Strip stray unbalanced trailing quote/slash/underscore/colon
        if line.count('"') % 2 == 1 and line.endswith('"'):
            line = line[:-1].rstrip()
        if line.count('"') % 2 == 1 and line.startswith('"'):
            line = line[1:].lstrip()
        line = re.sub(r'[\s_/|\\*=`~]+$', "", line)
        # Replace stray dashes/slashes/colons wedged directly between letters (e.g. "Phía-Hàny-có", "khôngl/thể")
        line = re.sub(r'(?<=[^\W\d_])[-/_]+(?=[^\W\d_])', " ", line)
        # Remove stray colon right after a normal word in the middle of a dialogue line ("Thần: Châm" -> "Thần Châm")
        line = re.sub(r'(?<=[^\W\d_]):(?=\s+[^\W\d_])', "", line)
        # Collapse multiple spaces
        line = re.sub(r"[ \t]{2,}", " ", line).strip()
        if line:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _has_keyword(line: str, keyword: str) -> bool:
    if len(keyword) > 3:
        return keyword in line
    return re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", line) is not None  # "me" is not in "mem"


def _is_watermark_line(line: str, keywords: list[str]) -> bool:
    low_line = line.lower()
    hits = [kw for kw in keywords if _has_keyword(low_line, kw)]
    if not hits:
        return False
    # The built-in phrases also occur in speech ("Ta xem phim tại nhà"); a credit always names a site or a team
    only_built_in = all(kw in DEFAULT_WATERMARK_KEYWORDS for kw in hits)
    return not (only_built_in and all(is_valid_vietnamese_syllable(w) for w in line.split()))


def _strip_watermark_lines(text: str, keywords: list[str]) -> str:
    """Remove only sub-lines matching any watermark keyword (preserves non-watermark sibling lines)."""
    low_kws = [kw.strip().lower() for kw in keywords if kw.strip()]
    if not low_kws:
        return text
    return "\n".join(line for line in text.splitlines() if not _is_watermark_line(line, low_kws)).strip()


def _normalize_accent_free(text: str) -> str:
    """Accent-free, space-free lowercase string used to match noisy duplicate subtitle cues."""
    no_acc = strip_vietnamese_accents(text).lower()
    return re.sub(r"[\s\W_]+", "", no_acc, flags=re.UNICODE)


def _are_fuzzy_duplicates(text_a: str, text_b: str, threshold: float) -> bool:
    na = _normalize_accent_free(text_a)
    nb = _normalize_accent_free(text_b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) <= 3:
        return False
    # Never merge two distinct clean sentences that differ by a whole added/removed word
    # (e.g. "Chàng ấy thế nào rồi?" followed by "Giờ chàng ấy thế nào rồi?").
    words_a = text_a.strip().split()
    words_b = text_b.strip().split()
    if (
        len(words_a) >= 3
        and len(words_b) >= 3
        and len(words_a) != len(words_b)
        and abs(len(na) - len(nb)) >= 2
        and vietnamese_cleanliness_score(text_a) >= 0.90
        and vietnamese_cleanliness_score(text_b) >= 0.90
    ):
        return False
    return SequenceMatcher(None, na, nb).ratio() >= threshold


def is_piece_of(prev: SubtitleEntry, cur: SubtitleEntry, options: CleanOptions | None = None) -> bool:
    """True when `cur` is the rest of the line `prev` that was cut in two, not a line of its own."""
    options = options or CleanOptions()
    if cur.start_ms - prev.end_ms > options.max_merge_gap_ms:
        return False  # the screen was empty in between
    na, nb = _normalize_accent_free(prev.text), _normalize_accent_free(cur.text)
    if na and na == nb:
        return True
    if all(e.confidence >= CLEAR_CONFIDENCE and vietnamese_cleanliness_score(e.text) >= 0.90 for e in (prev, cur)):
        # Both were read well, so different words mean different lines ("Quỷ dị", "Là quỷ dị"); one letter may be misread
        return (
            len(prev.text.split()) == len(cur.text.split())
            and re.findall(r"\d+", na) == re.findall(r"\d+", nb)
            and SequenceMatcher(None, na, nb).ratio() >= 0.9
        )
    return _are_fuzzy_duplicates(prev.text, cur.text, options.merge_similarity)


def same_line(text_a: str, text_b: str) -> bool:
    """True when both texts can be readings of one line (at least half of the letters agree)."""
    na, nb = _normalize_accent_free(text_a), _normalize_accent_free(text_b)
    return bool(na and nb) and SequenceMatcher(None, na, nb, autojunk=False).ratio() >= 0.5


def _copy(entry: SubtitleEntry) -> SubtitleEntry:
    return replace(entry)


def _put_in_order(report: CleanReport) -> None:
    report.entries.sort(key=lambda e: (e.start_ms, e.end_ms))
    for i, entry in enumerate(report.entries, start=1):
        entry.index = i
    report.changes.sort(key=lambda c: (c.start_ms, c.end_ms))
    report.kept_count = len(report.entries)


def rescue_lost_lines(original: list[SubtitleEntry], report: CleanReport) -> CleanReport:
    """
    Last check of every cleaning: a line that was read clearly and is neither in the result nor removed as a
    watermark comes back and is shown as doubtful. The stages before should never need it.
    """
    removed_on_purpose = {
        (c.start_ms, c.end_ms, c.before_text)
        for c in report.changes
        if c.action == "removed" and c.reason.startswith(WATERMARK_REASON)
    }
    beginning = defaultdict(list)  # more than one line at a time where two people speak at once
    for line in original:
        beginning[line.start_ms].append(line)
    # The entry that starts last at or before a line covers it; both lists are in time order
    starts = [e.start_ms for e in report.entries]
    rescued = 0
    back: list[SubtitleEntry] = []
    replaced: set[int] = set()
    for line in original:
        if (line.start_ms, line.end_ms, line.text) in removed_on_purpose or not read_clearly(line.text, line.confidence):
            continue
        # An equal line that ends where this one begins is another line
        near = [
            i
            for i in range(*_span(starts, line.start_ms))
            if line.start_ms == starts[i] or line.start_ms < report.entries[i].end_ms
        ]
        if any(_represents(report.entries[i].text, line.text) for i in near):
            continue
        beside = [other.text for other in beginning[line.start_ms] if other is not line]
        replaced.update(
            i
            for i in near
            if starts[i] == line.start_ms and not any(_represents(report.entries[i].text, text) for text in beside)
        )
        back.append(_copy(line))
        rescued += 1
    if not rescued:
        return report
    times = defaultdict(list)
    for line in back:
        times[line.start_ms].append(line)

    def about_them(change: CleanChange) -> bool:
        lines = times.get(change.start_ms, [])
        return bool(lines) and (len(lines) == len(beginning[change.start_ms]) or _is_about(change, lines))

    report.entries = [e for i, e in enumerate(report.entries) if i not in replaced] + back
    report.changes = [c for c in report.changes if not about_them(c)] + [
        CleanChange("keep", e.start_ms, e.end_ms, e.text, e.text, f"{DOUBT}: suýt bị mất, đã giữ lại câu đọc rõ") for e in back
    ]
    report.removed_count = sum(c.action == "removed" for c in report.changes)
    report.edited_count = sum(c.action == "edited" for c in report.changes)
    report.warnings.append(f"Đã giữ lại {rescued} câu đọc rõ suýt bị mất khi lọc.")
    _put_in_order(report)
    return report


def _span(starts: list[int], at: int) -> tuple[int, int]:
    """Indexes of the few entries that start last at or before `at`."""
    stop = bisect_right(starts, at)
    return max(0, stop - 3), stop


def _represents(result: str, line: str) -> bool:
    if same_line(result, line):
        return True
    # One sub-line may be left of two (the other one was a watermark)
    return any(same_line(part, sub) for part in result.splitlines() for sub in line.splitlines())


def _is_about(change: CleanChange, lines: list[SubtitleEntry]) -> bool:
    """Lines that begin at the same moment are told apart by their words."""
    return any(_represents(change.before_text, line.text) for line in lines)


def restore_change(report: CleanReport, change: CleanChange) -> bool:
    """Undo one removal or merge of the report: the lines come back exactly as they were."""
    if change.action not in ("removed", "merged") or not change.sources:
        return False
    if change.action == "merged":
        report.entries = [
            e
            for e in report.entries
            if (e.start_ms, e.end_ms) != (change.start_ms, change.end_ms)
            or not any(_represents(e.text, line.text) for line in change.sources)
        ]
        report.merged_count -= len(change.sources) - 1
    else:
        report.removed_count -= 1
    # An AI answer about the joined line no longer has a line that it belongs to
    report.changes = [
        c
        for c in report.changes
        if c is not change and (c.start_ms != change.start_ms or not _is_about(c, change.sources))
    ]
    for line in change.sources:
        report.entries.append(_copy(line))
        report.changes.append(CleanChange("keep", line.start_ms, line.end_ms, line.text, line.text, f"{DOUBT}: bạn đã giữ lại"))
    _put_in_order(report)
    return True


def _pick_cleaner_entry(entry_a: SubtitleEntry, entry_b: SubtitleEntry) -> SubtitleEntry:
    """Choose the higher-quality entry (preserving its confidence and crop_jpeg) when merging duplicates."""
    score_a = vietnamese_cleanliness_score(entry_a.text)
    score_b = vietnamese_cleanliness_score(entry_b.text)
    if abs(score_a - score_b) >= 0.04:
        return entry_a if score_a > score_b else entry_b
    if abs(entry_a.confidence - entry_b.confidence) >= 0.03:
        return entry_a if entry_a.confidence >= entry_b.confidence else entry_b
    # Prefer properly spaced text over glued text
    words_a = len(entry_a.text.split())
    words_b = len(entry_b.text.split())
    if words_a != words_b:
        return entry_a if words_a > words_b else entry_b
    # Prefer the cue sustained longer on screen (less likely to be a brief fade-in/out glitch)
    dur_a = entry_a.end_ms - entry_a.start_ms
    dur_b = entry_b.end_ms - entry_b.start_ms
    if dur_a != dur_b:
        return entry_a if dur_a > dur_b else entry_b
    return entry_a if len(entry_a.text) >= len(entry_b.text) else entry_b


def clean_subtitles_offline(
    entries: list[SubtitleEntry],
    options: CleanOptions | None = None,
) -> CleanReport:
    """
    Run deterministic offline subtitle cleaning and return cleaned entries + detailed diff report.
    """
    opts = options or CleanOptions()
    changes: list[CleanChange] = []
    removed_count = 0
    merged_count = 0
    edited_count = 0

    # Stage 1–3: Per-entry watermark stripping, short-noise dropping, and surface noise cleanup
    stage1_entries: list[tuple[SubtitleEntry, SubtitleEntry, str]] = []  # (cleaned entry, original, suspect note)

    for item in entries:
        orig_text = item.text
        text = orig_text
        duration_ms = max(0, item.end_ms - item.start_ms)
        suspect_note = ""

        if opts.remove_watermarks and opts.watermark_keywords:
            text = _strip_watermark_lines(text, opts.watermark_keywords)
            # Rows OCR could not read (empty text) are not watermarks: keep them for Vision / manual typing
            if not text and orig_text.strip():
                removed_count += 1
                changes.append(
                    CleanChange("removed", item.start_ms, item.end_ms, orig_text, "", WATERMARK_REASON, [_copy(item)])
                )
                continue

        if opts.remove_gibberish and not opts.preserve_gibberish_for_vision:
            score = vietnamese_cleanliness_score(text)
            if score < opts.min_cleanliness_score and not read_clearly(text, item.confidence):
                if opts.min_preserve_gibberish_ms > 0 and duration_ms >= opts.min_preserve_gibberish_ms:
                    # Recall-first safety: keep >=250ms noisy OCR cues (e.g. '/x', 'n:') so AI Vision
                    # or the user can inspect the original crop instead of losing a real dialogue timestamp!
                    suspect_note = f"{DOUBT} lỗi OCR (điểm sạch {score:.0%}, giữ mốc {duration_ms}ms)"
                else:
                    removed_count += 1
                    changes.append(
                        CleanChange(
                            "removed",
                            item.start_ms,
                            item.end_ms,
                            orig_text,
                            "",
                            f"Rác OCR ngắn {duration_ms}ms (điểm sạch {score:.0%})",
                            [_copy(item)],
                        )
                    )
                    continue

        if opts.strip_noise_chars and not opts.preserve_gibberish_for_vision and not suspect_note:
            cleaned_tmp = clean_surface_noise(text)
            if not cleaned_tmp:
                if opts.min_preserve_gibberish_ms > 0 and duration_ms >= opts.min_preserve_gibberish_ms:
                    suspect_note = f"{DOUBT} lỗi OCR (ký tự nhiễu, giữ mốc {duration_ms}ms)"
                else:
                    removed_count += 1
                    changes.append(
                        CleanChange(
                            "removed", item.start_ms, item.end_ms, orig_text, "", "Rỗng sau khi dọn ký tự", [_copy(item)]
                        )
                    )
                    continue
            else:
                text = cleaned_tmp
        elif opts.strip_noise_chars and not suspect_note:
            cleaned_tmp = clean_surface_noise(text)
            if cleaned_tmp:
                text = cleaned_tmp

        cleaned_entry = SubtitleEntry(
            index=item.index,
            start_ms=item.start_ms,
            end_ms=item.end_ms,
            text=text,
            confidence=item.confidence,
            crop_jpeg=item.crop_jpeg,
        )
        stage1_entries.append((cleaned_entry, item, suspect_note))

    # Stage 4: join the pieces of a line that the scanner cut in two
    final_entries: list[SubtitleEntry] = []
    # Track merged original lines and suspect notes for clean UI diff reporting
    group_originals: list[list[SubtitleEntry]] = []
    group_suspects: list[str] = []

    for cur_entry, cur_orig, cur_suspect in stage1_entries:
        if opts.merge_duplicates and final_entries and is_piece_of(final_entries[-1], cur_entry, opts):
            prev = final_entries[-1]
            winner = _pick_cleaner_entry(prev, cur_entry)
            prev.end_ms = max(prev.end_ms, cur_entry.end_ms)
            prev.text = winner.text
            prev.confidence = winner.confidence
            prev.crop_jpeg = winner.crop_jpeg or prev.crop_jpeg or cur_entry.crop_jpeg
            group_originals[-1].append(cur_orig)
            if not cur_suspect:
                group_suspects[-1] = ""
            merged_count += 1
        else:
            final_entries.append(
                SubtitleEntry(
                    index=len(final_entries) + 1,
                    start_ms=cur_entry.start_ms,
                    end_ms=cur_entry.end_ms,
                    text=cur_entry.text,
                    confidence=cur_entry.confidence,
                    crop_jpeg=cur_entry.crop_jpeg,
                )
            )
            group_originals.append([cur_orig])
            group_suspects.append(cur_suspect)

    # Build final diff items for kept/edited/merged/suspect rows
    for entry, orig_list, susp_note in zip(final_entries, group_originals, group_suspects):
        if len(orig_list) > 1:
            changes.append(
                CleanChange(
                    action="merged",
                    start_ms=entry.start_ms,
                    end_ms=entry.end_ms,
                    before_text="  |  ".join(o.text for o in orig_list),
                    after_text=entry.text,
                    reason=f"Gộp {len(orig_list)} dòng trùng",
                    sources=[_copy(o) for o in orig_list],
                )
            )
        elif orig_list[0].text != entry.text:
            edited_count += 1
            changes.append(
                CleanChange(
                    action="edited",
                    start_ms=entry.start_ms,
                    end_ms=entry.end_ms,
                    before_text=orig_list[0].text,
                    after_text=entry.text,
                    reason="Dọn nhiễu / Watermark",
                )
            )
        else:
            changes.append(
                CleanChange(
                    action="keep",
                    start_ms=entry.start_ms,
                    end_ms=entry.end_ms,
                    before_text=entry.text,
                    after_text=entry.text,
                    reason=susp_note or "Giữ nguyên",
                )
            )

    # Sort diff preview chronologically by timestamp
    changes.sort(key=lambda c: (c.start_ms, c.end_ms))

    return CleanReport(
        entries=final_entries,
        changes=changes,
        removed_count=removed_count,
        merged_count=merged_count,
        edited_count=edited_count,
        kept_count=len(final_entries),
    )

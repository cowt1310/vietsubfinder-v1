# Offline + AI Subtitle Cleaner Implementation Plan

> **For agentic workers:** Implementing inline task-by-task with TDD (failing test -> minimal implementation -> green verification -> commit).

**Goal:** Add a two-stage post-extraction subtitle cleaning workflow (instant Offline Vietnamese Cleaner + optional Gemini Pro/Flash or Ollama/OpenAI-compatible AI Proofreader with multi-key rotation, Diff Preview, and Undo) to VideoSubFinder Modern.

**Architecture:** Pure business logic lives in two decoupled core modules (`vsf_core/cleaner.py` for offline syllable/noise/watermark/fuzzy-merge cleaning and `vsf_core/ai_cleaner.py` for batched ID-preserving JSON proofreading and out-of-repo settings persistence). The UI layer (`vsf_ui/cleaner_dialog.py`, `vsf_ui/main_window.py`, `vsf_ui/subtitle_table.py`) invokes both cleanly with a background `QThread`, diff preview table, and undo stack.

**Tech Stack:** Python 3.12, PySide6, `requests`, `unicodedata`, `difflib`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-17-subtitle-cleaner-ai-design.md`

## Global Constraints
- Zero new third-party runtime dependencies (`requests` is already installed).
- API keys MUST NEVER be stored inside `d:\VideoSubFinder`; persist only in `%APPDATA%\VideoSubFinderModern\settings.json`.
- Original `start_ms` / `end_ms` timestamps MUST be strictly preserved per cue ID during AI proofreading.
- Support both 1 key and multiple Gemini API keys (one per line) with automatic failover on HTTP `429`.

## Review Focus
1. Multi-line cue containing 1 valid line + 1 watermark line (e.g. `Tập 238\n[Vietsub bởi HHPANDA.ME]`) must keep `Tập 238` instead of dropping the whole cue.
2. Multi-cue duplicate runs (3–4 noisy variations of the same spoken sentence like `#43–46`) must collapse into 1 cue keeping the cleanest version and full `[first.start_ms, last.end_ms]` span.
3. Short valid Vietnamese lines (`Tối lên`, `Sao nào?`, `Sếp Cẩu`, `Vâng`) must NOT be falsely deleted as gibberish.
4. AI batch failure or partial JSON output must preserve original lines for that batch instead of dropping or shifting timestamps.
5. Closing the cleaner dialog while an AI worker thread is running must cancel cleanly without crashing Qt.

---

### Task 1: Offline Vietnamese Subtitle Cleaner (`vsf_core/cleaner.py`)
- Create: `tests/test_cleaner.py` (TDD failing tests covering all 4 noise categories + Review Focus cases 1–3)
- Create: `vsf_core/cleaner.py` (`CleanOptions`, `CleanChange`, `CleanReport`, `vietnamese_cleanliness_score`, `clean_surface_noise`, `clean_subtitles_offline`)
- Verify: `pytest tests/test_cleaner.py -v`

### Task 2: AI Subtitle Proofreader & Out-of-Repo Settings (`vsf_core/ai_cleaner.py`)
- Create: `tests/test_ai_cleaner.py` (TDD tests with mocked HTTP for Gemini, Ollama/OpenAI, 429 multi-key rotation, malformed JSON fallback, and settings roundtrip)
- Create: `vsf_core/ai_cleaner.py` (`AICleanerConfig`, `parse_api_keys`, `list_available_models`, `proofread_subtitles_with_ai`, `load_cleaner_settings`, `save_cleaner_settings`)
- Verify: `pytest tests/test_ai_cleaner.py -v`

### Task 3: Cleaner Dialog & Undo Integration (`vsf_ui/cleaner_dialog.py`, `vsf_ui/subtitle_table.py`, `vsf_ui/main_window.py`)
- Modify: `vsf_ui/subtitle_table.py` (add `replace_entries`)
- Create: `vsf_ui/cleaner_dialog.py` (`SubtitleCleanerDialog`, `AICleanerWorker`, `FetchModelsWorker`)
- Modify: `vsf_ui/main_window.py` (add `✨ Lọc rác & AI` + `↩ Hoàn tác` buttons & undo stack)
- Test: headless PySide6 offscreen smoke tests in `tests/test_cleaner.py`

### Task 4: Real SRT Verification, Docs & Push
- Verify offline cleaner against the user's real 68-line `.srt` file.
- Run full `pytest -v`.
- Update `README.md` and push commits to `origin main`.

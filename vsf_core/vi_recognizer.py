"""
Dedicated Vietnamese text-line recognizer powered by AsterNet ONNX (MIT License).

Combines contrast-adaptive hardsub luminance normalization with non-autoregressive
BiLSTM + Multi-Head Attention CTC decoding in pure ONNX Runtime (zero PyTorch needed).
"""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import rapidocr
import requests

ASTERNET_ONNX_URL = (
    "https://huggingface.co/asterxlabs/asternet-vietnamese-ocr/resolve/main/asternet.onnx"
)
ASTERNET_VOCAB_URL = (
    "https://huggingface.co/asterxlabs/asternet-vietnamese-ocr/resolve/main/vocab.json"
)
ASTERNET_ONNX_NAME = "asternet_vi_rec.onnx"
ASTERNET_VOCAB_NAME = "asternet_vi_vocab.json"
# AsterNet's internal positional encoder has max sequence length T=256 (stride 4 -> 1024px max width)
MAX_ASTERNET_WIDTH = 1024


def get_models_cache_dir() -> Path:
    """Store Vietnamese ONNX weights inside RapidOCR's models directory so PyInstaller bundles them too."""
    rapid_dir = Path(rapidocr.__file__).resolve().parent / "models"
    try:
        rapid_dir.mkdir(parents=True, exist_ok=True)
        return rapid_dir
    except OSError:
        fallback = Path.home() / ".cache" / "videosubfinder_modern" / "models"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def ensure_vietnamese_model_files(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Ensure asternet_vi_rec.onnx and asternet_vi_vocab.json exist locally, downloading once if missing."""
    mdir = cache_dir or get_models_cache_dir()
    onnx_path = mdir / ASTERNET_ONNX_NAME
    vocab_path = mdir / ASTERNET_VOCAB_NAME

    if not vocab_path.exists() or vocab_path.stat().st_size < 100:
        resp = requests.get(ASTERNET_VOCAB_URL, timeout=30)
        resp.raise_for_status()
        vocab_path.write_bytes(resp.content)

    if not onnx_path.exists() or onnx_path.stat().st_size < 1_000_000:
        tmp_path = onnx_path.with_suffix(".onnx.part")
        with requests.get(ASTERNET_ONNX_URL, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp_path.replace(onnx_path)

    return onnx_path, vocab_path


def prepare_hardsub_line_rgb(bgr_line: np.ndarray) -> np.ndarray:
    """
    Normalize a video hardsub line strip into crisp dark-ink-on-white RGB for AsterNet.

    - If the strip is already dark text on a white background (e.g. K-Means output), keeps polarity.
    - If the strip is bright text with dark outline over a movie scene (typical hardsub),
      maps dark outline + scene background cleanly to white paper while preserving micro diacritics.
    """
    gray = cv2.cvtColor(bgr_line, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    border_rows = np.concatenate([gray[:2, :].ravel(), gray[max(0, h - 2) :, :].ravel()])
    border_median = float(np.median(border_rows)) if border_rows.size else 128.0
    p2 = float(np.percentile(gray, 2))

    # Use p2 (not p15) because thin crisp black text on a wide white strip covers only ~5-12% of pixels
    if border_median > 195.0 and (border_median - p2) > 80.0:
        rgb = cv2.cvtColor(bgr_line, cv2.COLOR_BGR2RGB)
        return cv2.copyMakeBorder(rgb, 0, 0, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    # Soft edges and glow around bright letters are paper too, otherwise they close the gaps of small accents
    p98 = float(np.percentile(gray, 98))
    p_high = max(180.0, p98)
    p_low = 0.7 * p98 if p98 >= 180.0 else 105.0
    norm_ink = np.clip((gray.astype(np.float32) - p_low) / max(20.0, p_high - p_low), 0.0, 1.0)
    clean_gray = ((1.0 - norm_ink) * 245.0 + 10.0).astype(np.uint8)
    padded = cv2.copyMakeBorder(clean_gray, 0, 0, 8, 8, cv2.BORDER_CONSTANT, value=252)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)


class VietnameseLineRecognizer:
    """Fast CPU-optimized ONNX Runtime recognizer for full-diacritic Vietnamese subtitle lines."""

    def __init__(self, cache_dir: Path | None = None, threads: int = 0) -> None:
        onnx_path, vocab_path = ensure_vietnamese_model_files(cache_dir)
        self._chars: list[str] = json.loads(vocab_path.read_text(encoding="utf-8"))["chars"]

        # Note: Dynamic-width BiLSTM executes ~30x faster on AVX2 CPUExecutionProvider (~23ms/line)
        # than DirectML shader recompilation, while text detection still runs on DirectML GPU!
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.log_severity_level = 3
        sess_opts.intra_op_num_threads = threads  # 0: all cores for one line; 1: callers run lines in parallel
        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")  # no busy waiting between lines
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    @property
    def chars(self) -> list[str]:
        """The alphabet; index 0 is the CTC blank."""
        return self._chars

    def recognize_line(self, bgr_line: np.ndarray) -> tuple[str, float]:
        """Recognize a single horizontal Vietnamese text line crop and return (text, confidence)."""
        return self.decode(self.log_probs(bgr_line))

    def log_probs(self, bgr_line: np.ndarray) -> np.ndarray:
        """Log probability of every letter (columns) at every step from left to right (rows)."""
        nothing = np.zeros((0, len(self._chars)), np.float32)
        if bgr_line is None or bgr_line.size == 0:
            return nothing
        h, w = bgr_line.shape[:2]
        if h < 6 or w < 6:
            return nothing

        rgb = prepare_hardsub_line_rgb(bgr_line)
        rh, rw = rgb.shape[:2]
        target_h = 32
        target_w = max(32, min(MAX_ASTERNET_WIDTH, int(round(rw * (target_h / float(rh))))))
        interp = cv2.INTER_AREA if rh > target_h else cv2.INTER_CUBIC
        resized = cv2.resize(rgb, (target_w, target_h), interpolation=interp)

        tensor = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, :, :, :]
        log_probs = self._session.run(None, {self._input_name: tensor})[0]
        # Shape: [T, 1, C]
        return log_probs[:, 0, :] if log_probs.ndim == 3 and log_probs.shape[1] == 1 else log_probs[0]

    def decode(self, seq: np.ndarray) -> tuple[str, float]:
        """Most likely letter of every step, repeated letters and blanks removed, and the mean probability."""
        if len(seq) == 0:
            return "", 0.0
        pred_ids = np.argmax(seq, axis=-1)
        chars_out: list[str] = []
        probs_out: list[float] = []
        prev_id = -1
        vocab_len = len(self._chars)

        for t_idx, tok in enumerate(pred_ids):
            tok_id = int(tok)
            if tok_id != 0 and tok_id != prev_id and tok_id < vocab_len:
                chars_out.append(self._chars[tok_id])
                probs_out.append(float(np.exp(seq[t_idx, tok_id])))
            prev_id = tok_id

        text = "".join(chars_out).strip()
        if not text:
            return "", 0.0
        avg_conf = float(sum(probs_out) / len(probs_out)) if probs_out else 0.0
        return text, avg_conf

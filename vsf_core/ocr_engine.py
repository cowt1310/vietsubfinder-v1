"""Cross-GPU ONNX Runtime (DirectML / CUDA / CPU) OCR wrapper built on RapidOCR 3."""

from __future__ import annotations

from typing import Any
import numpy as np
import onnxruntime as ort
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR


def detect_compute_provider(prefer_gpu: bool = True) -> tuple[str, str]:
    """
    Detect the best available ONNX Runtime execution provider on this machine.

    Returns (provider_code, human_readable_badge), where provider_code is one of:
    'dml', 'cuda', or 'cpu'.
    """
    available = ort.get_available_providers()
    if prefer_gpu:
        if "DmlExecutionProvider" in available:
            return "dml", "⚡ GPU DirectML (DirectX 12)"
        if "CUDAExecutionProvider" in available:
            return "cuda", "⚡ GPU NVIDIA CUDA"
    return "cpu", "🖥️ CPU"


class SubtitleOCREngine:
    """Thread-safe wrapper around RapidOCR configured for video subtitle crops."""

    def __init__(self, language: str = "multi", prefer_gpu: bool = True) -> None:
        self.language = language
        self.provider_code, self.device_label = detect_compute_provider(prefer_gpu)
        self._engine: RapidOCR | None = None

        if language != "images_only":
            self._engine = self._init_rapidocr(language, self.provider_code)

    def _build_params(self, language: str, provider_code: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "Global.log_level": "error",
            "Global.use_cls": False,  # Subtitles are horizontal; skipping 180-deg cls speeds up ~20%
            "EngineConfig.onnxruntime.use_dml": provider_code == "dml",
            "EngineConfig.onnxruntime.use_cuda": provider_code == "cuda",
        }

        if language == "latin":
            params["Rec.ocr_version"] = OCRVersion.PPOCRV5
            params["Rec.model_type"] = ModelType.MOBILE
            params["Rec.lang_type"] = LangRec.LATIN
        elif language == "korean":
            params["Rec.ocr_version"] = OCRVersion.PPOCRV5
            params["Rec.model_type"] = ModelType.MOBILE
            params["Rec.lang_type"] = LangRec.KOREAN
        else:
            # "multi": pre-bundled PP-OCRv6 small covers Chinese + English + Japanese offline
            params["Rec.ocr_version"] = OCRVersion.PPOCRV6
            params["Rec.model_type"] = ModelType.SMALL
            params["Rec.lang_type"] = LangRec.CH

        return params

    def _init_rapidocr(self, language: str, provider_code: str) -> RapidOCR:
        try:
            return RapidOCR(params=self._build_params(language, provider_code))
        except Exception:
            if provider_code != "cpu":
                # Graceful fallback to CPU if GPU driver / DirectX 12 fails on an older PC
                self.provider_code = "cpu"
                self.device_label = "🖥️ CPU (Fallback)"
                return RapidOCR(params=self._build_params(language, "cpu"))
            raise

    def recognize_crop(
        self,
        bgr_crop: np.ndarray,
        min_confidence: float = 0.45,
    ) -> tuple[str, float]:
        """
        Recognize subtitle lines inside a cropped BGR ROI frame.

        Returns (cleaned_multiline_text, average_confidence).
        """
        if self._engine is None or bgr_crop is None or bgr_crop.size == 0:
            return "", 0.0

        result = self._engine(bgr_crop, text_score=min_confidence)
        if not result or not result.txts or not result.scores:
            return "", 0.0

        items: list[tuple[float, float, float, str, float]] = []
        boxes = result.boxes
        for idx, (txt, score) in enumerate(zip(result.txts, result.scores)):
            cleaned = txt.strip()
            if not cleaned or float(score) < min_confidence:
                continue
            if boxes is not None and idx < len(boxes):
                box = np.asarray(boxes[idx], dtype=np.float32)
                y_center = float(np.mean(box[:, 1]))
                x_left = float(np.min(box[:, 0]))
                box_h = max(8.0, float(np.max(box[:, 1]) - np.min(box[:, 1])))
            else:
                y_center = float(idx * 30)
                x_left = 0.0
                box_h = 24.0
            items.append((y_center, x_left, box_h, cleaned, float(score)))

        if not items:
            return "", 0.0

        # Group boxes belonging to the same horizontal subtitle line, then sort top-to-bottom
        items.sort(key=lambda it: it[0])
        lines: list[list[tuple[float, str, float]]] = []
        current_line: list[tuple[float, str, float]] = [(items[0][1], items[0][3], items[0][4])]
        current_y = items[0][0]
        current_h = items[0][2]

        for y_c, x_l, b_h, txt, sc in items[1:]:
            if abs(y_c - current_y) <= 0.55 * max(current_h, b_h):
                current_line.append((x_l, txt, sc))
            else:
                lines.append(current_line)
                current_line = [(x_l, txt, sc)]
                current_y = y_c
                current_h = b_h
        lines.append(current_line)

        formatted_lines: list[str] = []
        all_scores: list[float] = []
        for ln in lines:
            ln.sort(key=lambda x: x[0])
            formatted_lines.append(" ".join(part[1] for part in ln))
            all_scores.extend(part[2] for part in ln)

        avg_conf = float(sum(all_scores) / len(all_scores)) if all_scores else 0.0
        return "\n".join(formatted_lines).strip(), avg_conf


"""Cross-GPU ONNX Runtime (DirectML / CUDA / CPU) OCR wrapper built on RapidOCR 3 + AsterNet VI."""

from __future__ import annotations

from typing import Any
import numpy as np
import onnxruntime as ort
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

from vsf_core.vi_recognizer import VietnameseLineRecognizer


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
    """Wrapper combining RapidOCR GPU text detection/recognition with AsterNet Vietnamese OCR."""

    def __init__(self, language: str = "vi", prefer_gpu: bool = True) -> None:
        self.language = language
        self.provider_code, self.device_label = detect_compute_provider(prefer_gpu)
        self._engine: RapidOCR | None = None
        self._vi_rec: VietnameseLineRecognizer | None = None

        if language != "images_only":
            self._engine = self._init_rapidocr(language, self.provider_code)
            if language == "vi":
                self._vi_rec = VietnameseLineRecognizer()

    def _build_params(self, language: str, provider_code: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "Global.log_level": "error",
            "Global.use_cls": False,
            "EngineConfig.onnxruntime.use_dml": provider_code == "dml",
            "EngineConfig.onnxruntime.use_cuda": provider_code == "cuda",
        }

        if language == "vi":
            # RapidOCR runs fast GPU text detection; Vietnamese recognition uses AsterNet
            params["Global.use_rec"] = False
        elif language == "latin":
            params["Rec.ocr_version"] = OCRVersion.PPOCRV5
            params["Rec.model_type"] = ModelType.MOBILE
            params["Rec.lang_type"] = LangRec.LATIN
        elif language == "korean":
            params["Rec.ocr_version"] = OCRVersion.PPOCRV5
            params["Rec.model_type"] = ModelType.MOBILE
            params["Rec.lang_type"] = LangRec.KOREAN
        else:
            params["Rec.ocr_version"] = OCRVersion.PPOCRV6
            params["Rec.model_type"] = ModelType.SMALL
            params["Rec.lang_type"] = LangRec.CH

        return params

    def _init_rapidocr(self, language: str, provider_code: str) -> RapidOCR:
        try:
            return RapidOCR(params=self._build_params(language, provider_code))
        except Exception:
            if provider_code != "cpu":
                self.provider_code = "cpu"
                self.device_label = "🖥️ CPU (Fallback)"
                return RapidOCR(params=self._build_params(language, "cpu"))
            raise

    def _recognize_vietnamese_crop(
        self,
        bgr_crop: np.ndarray,
        min_confidence: float,
    ) -> tuple[str, float]:
        """Detect text boxes on GPU via RapidOCR, merge same-row boxes, and recognize with AsterNet."""
        assert self._engine is not None and self._vi_rec is not None
        det_out = self._engine(bgr_crop, use_det=True, use_cls=False, use_rec=False, unclip_ratio=1.6)
        boxes = getattr(det_out, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return "", 0.0

        crop_h, crop_w = bgr_crop.shape[:2]
        min_box_h = max(11.0, 0.14 * crop_h)
        border_clip_min_h = max(18.0, 0.25 * crop_h)

        raw_rects: list[tuple[float, float, float, float, float, float]] = []
        for b in boxes:
            arr = np.asarray(b, dtype=np.float32)
            x1 = float(np.min(arr[:, 0]))
            y1 = float(np.min(arr[:, 1]))
            x2 = float(np.max(arr[:, 0]))
            y2 = float(np.max(arr[:, 1]))
            bh = y2 - y1
            bw = x2 - x1
            if bh < min_box_h or bw < 8.0:
                continue
            # Ignore half-sliced lines touching top/bottom ROI boundary (e.g. clipped Chinese sub below ROI)
            touches_top_or_bot = (y1 <= 3.0) or (y2 >= crop_h - 3.0)
            if touches_top_or_bot and bh < border_clip_min_h:
                continue
            yc = 0.5 * (y1 + y2)
            raw_rects.append((yc, bh, x1, y1, x2, y2))

        if not raw_rects:
            return "", 0.0

        # Group boxes belonging to the same horizontal subtitle line
        raw_rects.sort(key=lambda r: r[0])
        line_groups: list[list[tuple[float, float, float, float, float, float]]] = [[raw_rects[0]]]
        for rect in raw_rects[1:]:
            prev_yc = line_groups[-1][0][0]
            prev_bh = line_groups[-1][0][1]
            if abs(rect[0] - prev_yc) <= 0.55 * max(prev_bh, rect[1]):
                line_groups[-1].append(rect)
            else:
                line_groups.append([rect])

        recognized_lines: list[str] = []
        scores: list[float] = []

        for grp in line_groups:
            gx1 = min(r[2] for r in grp)
            gy1 = min(r[3] for r in grp)
            gx2 = max(r[4] for r in grp)
            gy2 = max(r[5] for r in grp)
            gh = max(8.0, gy2 - gy1)

            # Slight top/bottom margin (+8% top, +4% bottom) on top of unclip_ratio=1.6
            # keeps character height optimal (~54-56px -> 32px) while preserving top diacritics
            pad_top = int(round(0.08 * gh))
            pad_bot = int(round(0.04 * gh))
            pad_x = int(round(0.12 * gh))
            ix1 = max(0, int(np.floor(gx1)) - pad_x)
            iy1 = max(0, int(np.floor(gy1)) - pad_top)
            ix2 = min(crop_w, int(np.ceil(gx2)) + pad_x)
            iy2 = min(crop_h, int(np.ceil(gy2)) + pad_bot)

            if ix2 - ix1 < 10 or iy2 - iy1 < 8:
                continue

            line_strip = bgr_crop[iy1:iy2, ix1:ix2]
            txt, conf = self._vi_rec.recognize_line(line_strip)
            # Use slightly higher floor for CTC char probability to filter non-Vietnamese stroke noise
            effective_min_conf = max(min_confidence, 0.62)
            if txt and conf >= effective_min_conf:
                recognized_lines.append(txt)
                scores.append(conf)

        if not recognized_lines:
            return "", 0.0
        avg_conf = float(sum(scores) / len(scores))
        return "\n".join(recognized_lines).strip(), avg_conf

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

        if self.language == "vi" and self._vi_rec is not None:
            return self._recognize_vietnamese_crop(bgr_crop, min_confidence)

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

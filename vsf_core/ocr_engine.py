"""Cross-GPU ONNX Runtime (DirectML / CUDA / CPU) OCR wrapper built on RapidOCR 3 + AsterNet VI."""

from __future__ import annotations

import threading
from typing import Any
import cv2
import numpy as np
import onnxruntime as ort
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

from vsf_core.gpu_detector import fix_input_shapes
from vsf_core.stable_reader import LineRead, StableCueReader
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
        self._cue_reader: StableCueReader | None = None
        self._cue_reader_lock = threading.Lock()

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

    def _extract_vi_lines_from_boxes(
        self,
        bgr_crop: np.ndarray,
        boxes: Any,
        pad_v: int,
        effective_min_conf: float,
    ) -> tuple[str, float]:
        assert self._vi_rec is not None
        crop_h, crop_w = bgr_crop.shape[:2]
        min_box_h = max(11.0, 0.14 * crop_h)
        border_clip_min_h = max(18.0, 0.25 * crop_h)

        raw_rects: list[tuple[float, float, float, float, float, float]] = []
        full_height_rects: list[tuple[float, float, float, float, float, float]] = []
        for b in boxes:
            arr = np.asarray(b, dtype=np.float32)
            x1 = float(np.min(arr[:, 0]))
            y1 = max(0.0, float(np.min(arr[:, 1])) - pad_v)
            x2 = float(np.max(arr[:, 0]))
            y2 = min(float(crop_h), float(np.max(arr[:, 1])) - pad_v)
            bh = y2 - y1
            bw = x2 - x1
            if bh < min_box_h or bw < 8.0:
                continue
            touches_top = y1 <= 3.0
            touches_bot = y2 >= crop_h - 3.0
            if (touches_top or touches_bot) and bh < border_clip_min_h:
                continue
            yc = 0.5 * (y1 + y2)
            rect = (yc, bh, x1, y1, x2, y2)
            # In tall ROI strips (>= 75px), boxes spanning top-to-bottom are almost always
            # background snow/horses/clothing; keep them only if no interior boxes exist.
            if touches_top and touches_bot and crop_h >= 75:
                full_height_rects.append(rect)
            else:
                raw_rects.append(rect)

        if not raw_rects:
            raw_rects = full_height_rects
        if not raw_rects:
            return "", 0.0

        # Group boxes by horizontal row, then merge only closely adjacent same-height boxes
        # so nearby background blobs (armor/embroidery/trees) never swallow a real subtitle.
        raw_rects.sort(key=lambda r: r[0])
        row_groups: list[list[tuple[float, float, float, float, float, float]]] = [[raw_rects[0]]]
        for rect in raw_rects[1:]:
            prev_yc = row_groups[-1][0][0]
            prev_bh = row_groups[-1][0][1]
            if abs(rect[0] - prev_yc) <= 0.55 * max(prev_bh, rect[1]):
                row_groups[-1].append(rect)
            else:
                row_groups.append([rect])

        recognized_lines: list[str] = []
        scores: list[float] = []

        for r_grp in row_groups:
            r_grp.sort(key=lambda r: r[2])  # left-to-right by x1
            x_clusters: list[list[tuple[float, float, float, float, float, float]]] = [[r_grp[0]]]
            for rect in r_grp[1:]:
                prev_rect = x_clusters[-1][-1]
                prev_x2 = max(r[4] for r in x_clusters[-1])
                min_bh = min(prev_rect[1], rect[1])
                max_bh = max(prev_rect[1], rect[1])
                height_ratio = min_bh / max(1.0, max_bh)
                if (rect[2] - prev_x2) <= 1.0 * min_bh and height_ratio >= 0.65:
                    x_clusters[-1].append(rect)
                else:
                    x_clusters.append([rect])

            row_texts: list[str] = []
            row_scores: list[float] = []
            for grp in x_clusters:
                gx1 = min(r[2] for r in grp)
                gy1 = min(r[3] for r in grp)
                gx2 = max(r[4] for r in grp)
                gy2 = max(r[5] for r in grp)
                gh = max(8.0, gy2 - gy1)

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
                # Require stricter confidence on tiny 1-2 char fragments to reject background ticks
                box_min_conf = max(effective_min_conf, 0.65) if len(txt.strip()) <= 2 else effective_min_conf
                if txt and conf >= box_min_conf:
                    row_texts.append(txt)
                    row_scores.append(conf)

            if row_texts:
                recognized_lines.append(" ".join(row_texts))
                scores.extend(row_scores)

        if not recognized_lines:
            return "", 0.0
        avg_conf = float(sum(scores) / len(scores))
        return "\n".join(recognized_lines).strip(), avg_conf

    def _recognize_vietnamese_crop(
        self,
        bgr_crop: np.ndarray,
        min_confidence: float,
    ) -> tuple[str, float]:
        """Detect text boxes on GPU via RapidOCR, cluster cleanly, and recognize with AsterNet."""
        assert self._engine is not None and self._vi_rec is not None
        crop_h, crop_w = bgr_crop.shape[:2]
        effective_min_conf = max(min_confidence, 0.60)

        # Fast path: run DBNet directly without vertical padding (~2x faster on DirectML GPU)
        det_out = self._engine(bgr_crop, use_det=True, use_cls=False, use_rec=False, unclip_ratio=1.6)
        boxes = getattr(det_out, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            txt, conf = self._extract_vi_lines_from_boxes(bgr_crop, boxes, 0, effective_min_conf)
            if txt:
                return txt, conf

        # Fallback for wide banners where a tiny 1-2 word subtitle was missed or swallowed
        # by full-height background boxes in unpadded DBNet (scale- & height-invariant).
        if (crop_w / float(max(1, crop_h))) > 4.2:
            center_band = bgr_crop[int(0.10 * crop_h) : int(0.92 * crop_h), int(0.28 * crop_w) : int(0.72 * crop_w)]
            if center_band.size > 0:
                ch, cw = center_band.shape[:2]
                if cw > 640:
                    s = 640.0 / float(cw)
                    center_band = cv2.resize(center_band, (640, max(12, int(round(ch * s)))), interpolation=cv2.INTER_AREA)
                    ch, cw = center_band.shape[:2]
                gray_c = cv2.cvtColor(center_band, cv2.COLOR_BGR2GRAY)
                v_c = np.max(center_band, axis=2)
                bright_mask = ((gray_c >= 210) | (v_c >= 215)).astype(np.uint8)
                row_area = float(cw * max(12, int(round(cw * 0.095))))
                min_px = max(16, int(round(0.0014 * row_area)))
                bright_px = int(np.count_nonzero(bright_mask))
                bright_ratio = float(bright_px) / float(gray_c.size)
                if bright_px >= min_px and bright_ratio <= 0.45:
                    dark_mask = gray_c <= 95
                    outline_contact = cv2.dilate(bright_mask, np.ones((5, 5), np.uint8)) > 0
                    contact_px = int(np.count_nonzero(outline_contact & dark_mask))
                    if contact_px >= max(14, int(round(0.0011 * row_area))):
                        # Zoom into center 60% width + relative vertical padding so DBNet sees short cues clearly
                        sub_crop = bgr_crop[:, int(0.20 * crop_w) : int(0.80 * crop_w)]
                        pad_v = max(24, int(round(0.30 * crop_h)))
                        padded = cv2.copyMakeBorder(sub_crop, pad_v, pad_v, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                        det_pad = self._engine(padded, use_det=True, use_cls=False, use_rec=False, unclip_ratio=1.6)
                        pad_boxes = getattr(det_pad, "boxes", None)
                        if pad_boxes is not None and len(pad_boxes) > 0:
                            return self._extract_vi_lines_from_boxes(sub_crop, pad_boxes, pad_v, effective_min_conf)

        return "", 0.0

    def read_cue(
        self,
        raw: np.ndarray,
        darkest: np.ndarray,
        min_confidence: float = 0.45,
        above: tuple[np.ndarray, np.ndarray] | None = None,
        letters: np.ndarray | None = None,
        letters_above: np.ndarray | None = None,
    ) -> list[LineRead]:
        """Vietnamese only: read a cue from what stayed the same on screen; see stable_reader.py. Thread-safe."""
        return self._stable_reader().read(raw, darkest, min_confidence, above, letters, letters_above)

    def learn_overlays(self, image: np.ndarray | None) -> None:
        """Set the permanent watermark that read_cue leaves out (None: there is none, whatever the last video had)."""
        if image is not None or self._cue_reader is not None:
            self._stable_reader().learn_overlays(image)

    def _stable_reader(self) -> StableCueReader:
        with self._cue_reader_lock:
            if self._cue_reader is None:
                self._cue_reader = StableCueReader(self.provider_code)
                if self.provider_code != "cpu":
                    fix_input_shapes(self._cue_reader._detector)
            return self._cue_reader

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

"""
Measures where a scan spends the computer: decoder threads, detector sessions, recognizers on the graphics card.

    python scripts/bench_compute.py VIDEO [--start 180] [--seconds 180] [--full]

Prints one line per measurement: wall seconds, and "busy", the core seconds the whole computer worked
meanwhile (other programs included, so leave it alone). Reads the video only and writes nothing.
--full also scans and reads the range the way the program does, with and without sharing the computer.
"""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import onnxruntime as ort

from vsf_core import original_detector, workload
from vsf_core.gpu_detector import fix_input_shapes
from vsf_core.models import ScanConfig
from vsf_core.ocr_engine import SubtitleOCREngine
from vsf_core.stable_reader import StableCueReader


def busy_seconds() -> float:
    if sys.platform == "win32":
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return (kernel.value + user.value - idle.value) / 1e7  # kernel time includes idle time
    values = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    return (sum(values) - values[3] - values[4]) / os.sysconf("SC_CLK_TCK")


class Measure:
    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> "Measure":
        self.busy, self.wall = busy_seconds(), time.perf_counter()
        return self

    def __exit__(self, *_exc) -> None:
        wall, busy = time.perf_counter() - self.wall, busy_seconds() - self.busy
        share = 100 * busy / wall / (os.cpu_count() or 1)
        print(f"{self.name:58s} wall {wall:7.2f} s   busy {busy:7.1f} core-s   CPU {share:3.0f} %", flush=True)


def decoder_threads_seen(video: str) -> float:
    cap = cv2.VideoCapture(video)
    return cap.get(cv2.CAP_PROP_N_THREADS)


def signature(segments) -> list[tuple[int, int]]:
    return [(s.start_ms, s.end_ms) for s in segments]


def bench_scan(video: str, config: ScanConfig) -> list:
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    with workload.decoder_threads(1), ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        print("decoder threads in a child that should use 1:", pool.submit(decoder_threads_seen, video).result())
    result, first = [], None
    for count in ("1", "2", str(os.cpu_count()), "1"):  # "1" twice: the first run also fills the disk cache
        os.environ[workload.DECODER_THREADS] = count
        with Measure(f"scan, all processes, {count} decoder threads each"):
            result = list(original_detector.iter_original_segments(video, config))
        first = first or signature(result)
        if signature(result) != first:
            print("   !! other segments than before")
    os.environ.pop(workload.DECODER_THREADS)
    return result


def bench_detector(segments: list, provider: str) -> None:
    raw = segments[0].raw_crop_bgr
    left, right = int(0.2 * raw.shape[1]), int(0.8 * raw.shape[1])
    crops = [s.darkest_crop_bgr for s in segments[:30]]
    boxes = {}
    for kind in ("one session for all sizes", "one session per size"):
        reader = StableCueReader(provider)
        if kind.endswith("per size"):
            print("fixed sizes possible:", fix_input_shapes(reader._detector))
        for image in (raw, raw[:, left:right]):
            reader._find_rows(image, 0, raw.shape)  # warm up
        with Measure(f"detector {provider}, {kind}, {len(crops)} x same size"):
            same = [reader._find_rows(c, 0, c.shape) for c in crops]
        with Measure(f"detector {provider}, {kind}, {2 * len(crops)} x sizes in turn"):
            turn = [reader._find_rows(i, 0, c.shape) for c in crops for i in (c, c[:, left:right])]
        boxes[kind] = same + turn
        sessions = reader._detector.text_det.session
        if kind.endswith("per size"):
            print("   sizes:", sessions.shapes, "| fell back:", sum(s is sessions._general for s in sessions._sessions.values()))
    a, b = boxes.values()
    print("   boxes identical:", a == b, "| cues that differ:", sum(x != y for x, y in zip(a, b)))


def bench_recognizers(provider: str) -> None:
    """Fixed sizes only: with a new size for every line the graphics card has to compile every time."""
    from rapidocr import RapidOCR

    reader = StableCueReader(provider)
    vietnamese = reader._vietnamese._session
    cross = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False, "Global.use_det": False,
                             "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                             "EngineConfig.onnxruntime.use_dml": provider == "dml"})
    cross(np.zeros((48, 200, 3), np.uint8), use_det=False, use_cls=False, use_rec=True)  # loads the model
    general = cross.text_rec.session.session
    path = vietnamese._model_path
    rng = np.random.default_rng(0)
    for name, model, height in (("AsterNet", path, 32), ("multilingual", general._model_path, 48)):
        for batch in (1, 8):
            image = rng.random((batch, 3, height, 512), np.float32)
            for where in ("cpu", provider):
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.log_severity_level = 4
                probe = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
                for dim, size in zip(probe.get_inputs()[0].shape, image.shape):
                    if isinstance(dim, str):
                        options.add_free_dimension_override_by_name(dim, size)
                providers = ["CPUExecutionProvider"] if where == "cpu" else ["DmlExecutionProvider", "CPUExecutionProvider"]
                try:
                    session = ort.InferenceSession(model, sess_options=options, providers=providers)
                    feed = {session.get_inputs()[0].name: image}
                    session.run(None, feed)
                    with Measure(f"{name} on {where}, {batch} line(s) at once, 40 runs"):
                        for _ in range(40):
                            session.run(None, feed)
                except Exception as error:
                    print(f"{name} on {where}: {str(error)[:120]}")
                if provider == "cpu":
                    break


def bench_full(video: str, config: ScanConfig) -> None:
    from dataclasses import replace

    from vsf_core.pipeline import run_extraction_pipeline

    rows = []
    for share in (False, True):
        engine = SubtitleOCREngine("vi")
        with Measure(f"scan and read, share_cpu={share}"):
            entries = run_extraction_pipeline(video, replace(config, share_cpu=share), engine)
        rows.append([(e.start_ms, e.end_ms, e.text) for e in entries])
    print("   rows:", len(rows[0]), "| identical:", rows[0] == rows[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--start", type=int, default=180, help="seconds")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    config = ScanConfig(
        language="vi", detector="original", start_ms=args.start * 1000, end_ms=(args.start + args.seconds) * 1000
    )
    provider = SubtitleOCREngine("images_only").provider_code
    print("onnxruntime", ort.__version__, ort.get_available_providers(), "| cores", os.cpu_count(), "| uses", provider)
    segments = bench_scan(args.video, config)
    print(len(segments), "segments")
    bench_detector(segments, provider)
    bench_recognizers(provider)
    if args.full:
        bench_full(args.video, config)


if __name__ == "__main__":
    main()

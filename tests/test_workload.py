"""How much of the computer a scan may use, and detector sessions that keep one image size each."""

from __future__ import annotations

from concurrent.futures import Future
import os
import threading

import cv2
import numpy as np
import pytest

from vsf_core import original_detector, pipeline, workload
from vsf_core.gpu_detector import FixedShapeSessions
from vsf_core.models import CandidateSegment, ScanConfig


@pytest.mark.parametrize("cpus, normal, sharing", [(16, 8, 4), (12, 8, 3), (8, 7, 2), (4, 3, 1), (2, 1, 1), (1, 1, 1)])
def test_sharing_uses_at_most_half_of_the_cores_for_scanning_and_reading_together(monkeypatch, cpus, normal, sharing):
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert workload.worker_count(share_cpu=False) == normal
    assert workload.worker_count(share_cpu=True) == sharing
    assert 2 * sharing <= max(2, cpus // 2)


def test_lowering_the_priority_never_fails():
    done = []

    def work() -> None:
        workload.lower_thread_priority()
        done.append(True)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert done == [True]


def test_processes_started_meanwhile_inherit_the_number_of_decoder_threads(monkeypatch):
    monkeypatch.delenv(workload.DECODER_THREADS, raising=False)
    with workload.decoder_threads(1):
        assert os.environ[workload.DECODER_THREADS] == "1"
    assert workload.DECODER_THREADS not in os.environ
    monkeypatch.setenv(workload.DECODER_THREADS, "3")  # chosen by the user
    with workload.decoder_threads(1):
        assert os.environ[workload.DECODER_THREADS] == "3"
    assert os.environ[workload.DECODER_THREADS] == "3"


@pytest.mark.parametrize("share", [False, True])
def test_scan_takes_fewer_processes_when_it_shares_the_computer(monkeypatch, share):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    used = []
    monkeypatch.setattr(original_detector, "_scan_parallel", lambda *a: used.append(a[3]) or iter(()))
    monkeypatch.setattr(
        original_detector, "probe_video", lambda p: original_detector.VideoMetadata(str(p), 1280, 720, 25.0, 9000, 360_000)
    )
    list(original_detector.iter_original_segments("a.mp4", ScanConfig(share_cpu=share)))
    assert used == [4 if share else 8]


@pytest.mark.parametrize("share", [False, True])
def test_readers_run_with_low_priority_and_leave_the_image_library_as_it_was(monkeypatch, share):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    lowered, names, inside = set(), set(), []
    monkeypatch.setattr(workload, "lower_thread_priority", lambda: lowered.add(threading.current_thread().name))
    gate = threading.Barrier(4 if share else 8, timeout=20)

    class Engine:
        def learn_overlays(self, image) -> None: ...

        def read_cue(self, raw, darkest, minimum, *more):
            names.add(threading.current_thread().name)
            inside.append(cv2.getNumThreads())
            gate.wait()
            return []

    crop = np.zeros((4, 4, 3), np.uint8)
    segments = [CandidateSegment(i, i + 1, crop, raw_crop_bgr=crop, darkest_crop_bgr=crop) for i in range(8)]
    overlay: Future = Future()
    overlay.set_result(None)
    before = cv2.getNumThreads()
    cv2.setNumThreads(3)
    try:
        assert len(list(pipeline._read_in_parallel(Engine(), iter(segments), overlay, ScanConfig(share_cpu=share)))) == 8
        assert cv2.getNumThreads() == 3
    finally:
        cv2.setNumThreads(before)
    assert len(names) == (4 if share else 8) and names <= lowered
    assert set(inside) == {1}


class _Session:
    """Stands for an ONNX session; remembers which image sizes it was built for and has seen."""

    def __init__(self, shape=None) -> None:
        self.shape, self.seen = shape, []

    def __call__(self, image: np.ndarray) -> np.ndarray:
        self.seen.append(image.shape)
        return image + 1


def test_every_image_size_gets_a_session_of_its_own():
    built: list[_Session] = []

    def build(shape):
        built.append(_Session(shape))
        return built[-1]

    general = _Session()
    sessions = FixedShapeSessions(general, build, limit=2)
    wide, small, other = np.zeros((1, 3, 32, 64)), np.zeros((1, 3, 32, 32)), np.zeros((1, 3, 64, 64))
    for image in (wide, small, wide, small, other):
        assert (sessions(image) == 1).all()
    assert [s.shape for s in built] == [wide.shape, small.shape]
    assert built[0].seen == [wide.shape] * 2 and built[1].seen == [small.shape] * 2
    assert general.seen == [other.shape]  # more sizes than expected: no session for each


def test_general_session_takes_over_when_a_fixed_one_cannot_be_built_or_fails():
    def broken(shape):
        raise RuntimeError("no device")

    general = _Session()
    sessions = FixedShapeSessions(general, broken)
    image = np.zeros((1, 3, 32, 64))
    sessions(image), sessions(image)
    assert general.seen == [image.shape] * 2

    class Failing(_Session):
        def __call__(self, image):
            raise RuntimeError("device lost")

    sessions = FixedShapeSessions(general, Failing)
    assert (sessions(image) == 1).all()
    assert len(general.seen) == 3


def test_detector_with_fixed_sizes_finds_exactly_the_same_boxes():
    from vsf_core.gpu_detector import fix_input_shapes
    from vsf_core.stable_reader import StableCueReader

    image = np.zeros((195, 1300, 3), np.uint8)
    cv2.putText(image, "Xin chao cac ban", (300, 110), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 5)
    reader = StableCueReader("cpu")
    images = (image, image[:, 260:1040])
    before = [reader._find_rows(i, 0, image.shape) for i in images]
    reader = StableCueReader("cpu")  # RapidOCR loads the detector only when it is used
    assert fix_input_shapes(reader._detector)
    assert [reader._find_rows(i, 0, image.shape) for i in images] == before
    assert before[0]
    sessions = reader._detector.text_det.session
    assert isinstance(sessions, FixedShapeSessions) and len(sessions.shapes) == 2


def test_unknown_version_of_the_ocr_library_is_left_alone():
    from types import SimpleNamespace

    from vsf_core.gpu_detector import fix_input_shapes

    assert not fix_input_shapes(SimpleNamespace(text_det=None))
    assert not fix_input_shapes(SimpleNamespace(text_det=SimpleNamespace(session=object())))


def test_reader_on_the_graphics_card_gets_the_fixed_sizes(monkeypatch):
    from vsf_core import ocr_engine

    readers = []
    monkeypatch.setattr(ocr_engine, "StableCueReader", lambda code: readers.append(code) or type("R", (), {"_detector": code}))
    fixed = []
    monkeypatch.setattr(ocr_engine, "fix_input_shapes", fixed.append)
    engine = ocr_engine.SubtitleOCREngine("images_only", prefer_gpu=False)
    for code in ("cpu", "dml"):
        engine.provider_code, engine._cue_reader = code, None
        engine._stable_reader()
    assert readers == ["cpu", "dml"] and fixed == ["dml"]

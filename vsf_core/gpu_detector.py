"""
Text detector sessions that never change their image size.

DirectML compiles the network for the size of the image and does so again whenever the size differs
from the previous one (DmlRuntimeFusedGraphKernel.cpp in ONNX Runtime). A scan uses only two or three
sizes, but in turn. So every size gets its own session with the size fixed in advance, which also lets
DirectML build the whole network as one piece. The result is the same as with the general session.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import onnxruntime as ort
from rapidocr import RapidOCR

Shape = tuple[int, ...]


class FixedShapeSessions:
    """Takes the place of RapidOCR's session. Like that one it must not run twice at the same time."""

    def __init__(
        self,
        general: Callable[[np.ndarray], np.ndarray],
        build: Callable[[Shape], Callable[[np.ndarray], np.ndarray]],
        limit: int = 4,
    ) -> None:
        self._general = general
        self._build = build
        self._limit = limit
        self._sessions: dict[Shape, Callable[[np.ndarray], np.ndarray]] = {}

    @property
    def shapes(self) -> list[Shape]:
        return list(self._sessions)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        shape = image.shape
        if shape not in self._sessions:
            if len(self._sessions) >= self._limit:
                return self._general(image)
            try:
                self._sessions[shape] = self._build(shape)
            except Exception:  # whatever the driver does not like: the general session still works
                self._sessions[shape] = self._general
        session = self._sessions[shape]
        if session is self._general:
            return session(image)
        try:
            return session(image)
        except Exception:
            self._sessions[shape] = self._general
            return self._general(image)


def _build_like(general: ort.InferenceSession, model_path: str, shape: Shape) -> Callable[[np.ndarray], np.ndarray]:
    source = general.get_inputs()[0]
    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.enable_cpu_mem_arena = False
    if general.get_providers()[0] != "CPUExecutionProvider":
        # The little that is left for the CPU needs no threads that wait for work in a busy loop
        options.intra_op_num_threads = 1
    for name, size in zip(source.shape, shape):
        if isinstance(name, str):
            options.add_free_dimension_override_by_name(name, size)
    used = general.get_provider_options()
    session = ort.InferenceSession(
        model_path, sess_options=options, providers=[(name, used.get(name, {})) for name in general.get_providers()]
    )
    outputs = [session.get_outputs()[0].name]
    return lambda image: session.run(outputs, {source.name: image})[0]


def fix_input_shapes(engine: RapidOCR) -> bool:
    """
    Make the text detector of this engine keep one session for each image size.

    False when this version of RapidOCR is built differently; the engine is then left as it is.
    """
    if engine.text_det is None and hasattr(engine, "_load_det_model"):
        engine._load_det_model()  # newer versions load it only when it is needed
    detector = engine.text_det
    general = getattr(getattr(detector, "session", None), "session", None)
    path = getattr(general, "_model_path", None)  # the file RapidOCR has chosen (and downloaded)
    if not path:
        return False
    detector.session = FixedShapeSessions(detector.session, lambda shape: _build_like(general, path, shape))
    return True

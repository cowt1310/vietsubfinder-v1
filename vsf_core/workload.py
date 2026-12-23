"""
How much of the computer a scan uses.

Scanning and reading run at the same time, each on several cores. They always run with a lower
priority than normal programs, so what the user does goes first; with `share_cpu` they also use
only about half of the cores (cooler, quieter, and slower).
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
import sys
from typing import Iterator

MAX_WORKERS = 8
DECODER_THREADS = "OPENCV_FFMPEG_THREADS"  # read by OpenCV whenever it opens a video
_BELOW_NORMAL_PROCESS = 0x4000  # BELOW_NORMAL_PRIORITY_CLASS
_BELOW_NORMAL_THREAD = -1  # THREAD_PRIORITY_BELOW_NORMAL


def worker_count(share_cpu: bool = False) -> int:
    """Processes that scan, and also threads that read: both kinds work at the same time."""
    cpus = os.cpu_count() or 2
    return max(1, min(MAX_WORKERS, cpus // 4 if share_cpu else cpus - 1))


def lower_process_priority() -> None:
    """Let normal programs go first (Windows; elsewhere the system decides)."""
    if sys.platform == "win32":
        kernel = _kernel32()
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), _BELOW_NORMAL_PROCESS)


def lower_thread_priority() -> None:
    """The same for the calling thread only, so that the window of this program stays quick."""
    if sys.platform == "win32":
        kernel = _kernel32()
        kernel.SetThreadPriority(kernel.GetCurrentThread(), _BELOW_NORMAL_THREAD)


def _kernel32():
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    return kernel


@contextmanager
def decoder_threads(count: int) -> Iterator[None]:
    """
    Processes started inside decode video with `count` threads.

    By default FFmpeg starts one thread per core in every process: 8 processes on 16 cores would
    keep 128 of them. A number the user has set in the environment stays.
    """
    if DECODER_THREADS in os.environ:
        yield
        return
    os.environ[DECODER_THREADS] = str(count)
    try:
        yield
    finally:
        os.environ.pop(DECODER_THREADS, None)

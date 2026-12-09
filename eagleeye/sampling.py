"""Adaptive frame sampling for files, webcams and network streams.

Sampling is dense (``base_interval_s``) while the scene moves and sparse
(``idle_interval_s``) while it is still. Motion is measured by differencing a
small grayscale copy of each candidate frame against the last sampled one.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

_MOTION_SIZE = (160, 90)
_PIXEL_DELTA = 25  # grayscale levels a pixel must change to count as motion


@dataclass
class SampledFrame:
    index: int  # frame number in the source
    t: float  # seconds from the start of the source
    image: np.ndarray  # BGR
    motion: float  # fraction of pixels that changed since the last sample
    read_at: float  # time.perf_counter() when the frame was decoded


@dataclass
class SourceInfo:
    fps: float
    frame_count: int  # 0 for live sources
    width: int
    height: int
    is_live: bool

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps and self.frame_count else 0.0


def _motion_fraction(previous: np.ndarray | None, current: np.ndarray) -> float:
    if previous is None:
        return 1.0
    delta = cv2.absdiff(previous, current)
    return float(np.count_nonzero(delta > _PIXEL_DELTA)) / delta.size


def _small_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.resize(image, _MOTION_SIZE), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def open_source(source: str | int) -> tuple[cv2.VideoCapture, SourceInfo]:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    is_live = isinstance(source, int) or frame_count <= 0 or str(source).startswith(("rtsp://", "http://", "https://"))
    info = SourceInfo(
        fps=fps if fps > 0 else 30.0,
        frame_count=0 if is_live else frame_count,
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        is_live=is_live,
    )
    return capture, info


def sample_frames(
    capture: cv2.VideoCapture,
    info: SourceInfo,
    base_interval_s: float,
    idle_interval_s: float,
    motion_threshold: float,
    max_seconds: float | None = None,
) -> Iterator[SampledFrame]:
    """Yield frames at an interval that tightens while the scene moves.

    For files, time comes from the frame number; for live sources, from the
    wall clock, because live FPS metadata is often wrong.
    """
    started = time.perf_counter()
    next_sample_t = 0.0
    previous_small: np.ndarray | None = None
    index = -1

    while True:
        index += 1
        if info.is_live:
            ok, image = capture.read()
            t = time.perf_counter() - started
        else:
            t = index / info.fps
            if t + 1e-9 < next_sample_t:
                # grab() skips decoding of frames we will not look at.
                if not capture.grab():
                    return
                continue
            ok, image = capture.read()
        if not ok or image is None:
            return
        if max_seconds is not None and t > max_seconds:
            return
        if info.is_live and t + 1e-9 < next_sample_t:
            continue

        small = _small_gray(image)
        motion = _motion_fraction(previous_small, small)
        previous_small = small
        interval = base_interval_s if motion >= motion_threshold else idle_interval_s
        next_sample_t = t + interval
        yield SampledFrame(index=index, t=t, image=image, motion=motion, read_at=time.perf_counter())

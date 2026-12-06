"""Decode video frames without imposing a face detector or reconstruction model."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    reported_frames: int
    width: int
    height: int


def open_video(path):
    """Return an OpenCV capture and validated stream metadata.

    The caller owns the capture and must release it. Frames returned by OpenCV
    are BGR; timestamps should be derived from decoded frame indices and fps.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Video not found: {path}')
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f'Cannot decode video: {path}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f'Invalid video metadata: {path}')
    return capture, VideoInfo(str(path.resolve()), fps, max(count, 0), width, height)


def inspect_video(path):
    """Decode every frame and report discrepancies with container metadata."""
    capture, info = open_video(path)
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.shape != (info.height, info.width, 3):
                raise ValueError(f'Invalid decoded frame {count} in {path}')
            count += 1
    finally:
        capture.release()
    if not count:
        raise ValueError(f'Video contains no decodable frames: {path}')
    return info, count

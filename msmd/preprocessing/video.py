"""Prepare a fixed-rate video timeline."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2

FPS = 25


def execute(*args, cwd=None):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)


def iter_frames(path):
    capture = cv2.VideoCapture(str(path))
    count = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if abs(fps - FPS) > 1e-3:
            raise ValueError(f"Expected a {FPS} FPS video: {path}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            count += 1
            yield frame
    finally:
        capture.release()
    if not count:
        raise ValueError(f"No decodable frames: {path}")


def read_frames(path):
    return list(iter_frames(path))


@dataclass(frozen=True)
class PreparedVideo:
    path: Path
    frame_count: int
    fps: int = FPS


def prepare_video(source, output, ffmpeg):
    execute(
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        source,
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        f"fps={FPS}",
        "-c:v",
        "mpeg4",
        "-q:v",
        "2",
        output,
    )
    return PreparedVideo(output, sum(1 for _ in iter_frames(output)))

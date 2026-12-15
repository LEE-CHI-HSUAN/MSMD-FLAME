"""Launch tracker workers and validate their common file interface."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .coefficients import read_track
from .video import PreparedVideo, execute

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = {"spectre": 50, "flame-head-tracker": 100}


class Tracker(Protocol):
    backend: str

    def track(
        self, video: PreparedVideo, export: Path
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class SubprocessTracker:
    backend: str
    checkout: Path
    python: Path
    assets: Path
    device: str

    def track(self, video, export):
        execute(
            self.python,
            "-B",
            ROOT / "tools/track_expression.py",
            self.backend,
            "--checkout",
            self.checkout,
            "--assets",
            self.assets,
            "--video",
            video.path,
            "--output",
            export,
            "--device",
            self.device,
        )
        width = CHANNELS[self.backend]
        return read_track(export, video.frame_count, width)

"""Video-to-coefficient workflow independent of MSMD inference."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .basis import verify_basis
from .coefficients import load_stats, prepare_motion
from .tracker import Tracker
from .video import prepare_video


@dataclass(frozen=True)
class CoefficientResult:
    native: Path
    raw_motion: Path
    normalized_motion: Path | None
    manifest: Path


def track_video(tracker, prepared, export, source_basis, target_basis):
    expression, jaw = tracker.track(prepared, export)
    verify_basis(source_basis, target_basis, expression.shape[1])
    return expression, jaw


def extract_coefficients(
    video,
    output,
    tracker: Tracker,
    source_basis,
    target_basis,
    *,
    ffmpeg="ffmpeg",
    stats_path=None,
    padding="zero",
):
    if padding not in {"zero", "mean"}:
        raise ValueError(f"Unknown padding mode: {padding}")
    if stats_path is None and padding == "mean":
        raise ValueError("Mean padding requires --stats")
    mean, std = (
        load_stats(stats_path) if stats_path else (np.zeros(106, np.float32), None)
    )
    output.mkdir(parents=True)
    prepared = prepare_video(video, output / "source_25fps.mp4", ffmpeg)
    native = output / "native.npz"
    expression, jaw = track_video(tracker, prepared, native, source_basis, target_basis)
    raw, normalized = prepare_motion(expression, jaw, mean, std, padding)
    result = CoefficientResult(
        native,
        output / "motion_raw.npy",
        output / "motion_normalized.npy" if normalized is not None else None,
        output / "manifest.json",
    )
    np.save(result.raw_motion, raw)
    if result.normalized_motion is not None:
        np.save(result.normalized_motion, normalized)
    manifest = {
        "source": str(video),
        "backend": tracker.backend,
        "fps": prepared.fps,
        "frames": prepared.frame_count,
        "expression_channels": expression.shape[1],
        "padding": padding,
        "source_basis": str(source_basis),
        "target_basis": str(target_basis),
        "stats": str(stats_path) if stats_path else None,
        "head_fill": "training mean" if stats_path else "raw zero",
        "channel_order": ["expression[100]", "jaw[3]", "head[3]"],
    }
    result.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return result

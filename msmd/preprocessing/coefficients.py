"""Track validation and NumPy-only motion preparation."""

import numpy as np


def read_track(path, count, channels):
    with np.load(path, allow_pickle=False) as archive:
        indices = archive["indices"]
        expression = archive["expression"].astype(np.float32)
        jaw = archive["jaw"].astype(np.float32)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(
            f"{path}: frame indices must be a one-dimensional integer array"
        )
    if not np.array_equal(indices, np.arange(count)):
        missing = sorted(set(range(count)) - set(indices.tolist()))
        raise ValueError(f"{path}: missing frames {missing}, or invalid frame indices")
    if expression.shape != (count, channels) or jaw.shape != (count, 3):
        raise ValueError(f"{path}: incompatible expression or jaw shape")
    if not np.isfinite(expression).all() or not np.isfinite(jaw).all():
        raise ValueError(f"{path}: nonfinite tracker output")
    return expression, jaw


def load_stats(path):
    with np.load(path, allow_pickle=False) as archive:
        stats = {
            key: archive[key].astype(np.float32)
            for key in ("exp_mean", "exp_std", "pose_mean", "pose_std")
        }
    for key, value in stats.items():
        size = 100 if key.startswith("exp_") else 6
        if value.shape != (size,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key} in {path}")
        if key.endswith("_std") and np.any(value <= 0):
            raise ValueError(f"Nonpositive {key} in {path}")
    mean = np.concatenate((stats["exp_mean"], stats["pose_mean"]))
    std = np.concatenate((stats["exp_std"], stats["pose_std"])) + np.float32(1e-9)
    return mean, std


def pack_motion(expression, jaw, mean, padding):
    count, channels = expression.shape
    raw = np.broadcast_to(mean, (count, 106)).copy()
    raw[:, :channels] = expression
    if padding == "zero":
        raw[:, channels:100] = 0
    raw[:, 100:103] = jaw
    return raw


def prepare_motion(expression, jaw, mean, std, padding):
    raw = pack_motion(expression, jaw, mean, padding)
    return raw, (raw - mean) / std if std is not None else None

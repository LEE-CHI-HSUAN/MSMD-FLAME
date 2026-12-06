"""Preparation for the fork's 100-expression, full-pose dataset format."""
from pathlib import Path

import numpy as np


def load_statistics(config, explicit=None):
    """Load 106-channel statistics, recording where they came from."""
    if explicit:
        path, source = Path(explicit), 'explicit --stats'
    else:
        configured = Path(getattr(config, 'stats_file', '') or '')
        if configured.is_file():
            path, source = configured, 'checkpoint-configured LMDB statistics'
        else:
            path = Path(__file__).resolve().parents[2] / 'coef_stats.npz'
            source = 'author-repository coef_stats.npz; checkpoint references an unavailable LMDB copy'
    if not path.is_file():
        raise FileNotFoundError(f'Normalization statistics not found: {path}')
    with np.load(path, allow_pickle=False) as archive:
        stats = dict(archive)
    for group, size in (('exp', 100), ('pose', 6)):
        for suffix in ('mean', 'std'):
            key = f'{group}_{suffix}'
            value = stats.get(key)
            if value is None or value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f'{path}: {key} must be finite with shape ({size},)')
            if suffix == 'std' and np.any(value <= 0):
                raise ValueError(f'{path}: {key} must be positive')
    return path, source, stats


def resample_motion(motion, source_fps, target_fps):
    """Match the dataset loader's endpoint-aligned linear interpolation."""
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 2 or not motion.shape[0] or not motion.shape[1] or not np.isfinite(motion).all():
        raise ValueError('Motion must be a nonempty finite [T, D] array')
    if not np.isfinite(source_fps) or not np.isfinite(target_fps) or source_fps <= 0 or target_fps <= 0:
        raise ValueError('Frame rates must be finite and positive')
    if source_fps == target_fps:
        return motion.copy()
    count = round(len(motion) / source_fps * target_fps)
    if count < 1:
        raise ValueError('Resampling would produce no frames')
    if len(motion) == 1:
        raise ValueError('Cannot resample a single-frame reference')
    old = np.linspace(0, 1, len(motion))
    new = np.linspace(0, 1, count)
    return np.stack([np.interp(new, old, motion[:, i]) for i in range(motion.shape[1])], axis=1).astype(np.float32)


def prepare_motion(motion, *, input_kind, expected_dim, stats=None):
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 2 or not motion.shape[0] or motion.shape[1] != expected_dim:
        raise ValueError(f'Expected nonempty [T, {expected_dim}] motion, got {motion.shape}')
    if not np.isfinite(motion).all():
        raise ValueError('Motion contains NaN or infinity')
    if input_kind == 'normalized':
        if stats is not None:
            raise ValueError('Do not pass statistics for already normalized motion')
        return motion.copy()
    if input_kind != 'raw':
        raise ValueError('input_kind must be raw or normalized')
    if expected_dim != 106:
        raise ValueError('Raw conversion is only verified for the 106-channel dataset; provide normalized checkpoint-compatible motion')
    if stats is None:
        raise ValueError('Raw motion requires the exact training statistics')
    means, stds = [], []
    for group, size in [('exp', 100), ('pose', 6)]:
        if f'{group}_mean' not in stats or f'{group}_std' not in stats:
            raise ValueError(f'Statistics must contain {group}_mean and {group}_std')
        mean = np.asarray(stats[f'{group}_mean'], dtype=np.float32)
        std = np.asarray(stats[f'{group}_std'], dtype=np.float32)
        if mean.shape != (size,) or std.shape != (size,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any():
            raise ValueError(f'Invalid {group} statistics')
        means.append(mean)
        stds.append(std)
    result = (motion - np.concatenate(means)) / (np.concatenate(stds) + 1e-9)
    if not np.isfinite(result).all():
        raise ValueError('Normalization produced non-finite values')
    return result

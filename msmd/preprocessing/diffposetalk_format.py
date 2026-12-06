"""Apply DiffPoseTalk's coefficient filtering and pose conversion steps."""
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp


def interpolate_rotation_gaps(rotations, *, max_gap=0):
    """Fill only bounded missing 3D rotations; reject endpoints and long gaps."""
    rotations = np.asarray(rotations, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3) or not len(rotations):
        raise ValueError(f'Expected nonempty [T,3,3] rotation matrices, got {rotations.shape}')
    if max_gap < 0:
        raise ValueError('max_gap must be nonnegative')
    valid = np.isfinite(rotations).all(axis=(1, 2))
    indices = np.flatnonzero(valid)
    if len(indices) < 2 or indices[0] != 0 or indices[-1] != len(rotations) - 1:
        raise ValueError('Head pose has a missing endpoint or fewer than two valid frames')
    gaps = np.diff(indices) - 1
    if len(gaps) and gaps.max() > max_gap:
        raise ValueError(f'Head pose gap exceeds max_gap={max_gap}')
    valid_matrices = rotations[indices]
    if not np.allclose(
        np.swapaxes(valid_matrices, 1, 2) @ valid_matrices,
        np.eye(3), atol=1e-3,
    ) or not np.allclose(np.linalg.det(valid_matrices), 1.0, atol=1e-3):
        raise ValueError('Head pose contains matrices outside SO(3)')
    valid_rotations = Rotation.from_matrix(valid_matrices)
    if len(indices) == len(rotations):
        return valid_rotations.as_matrix(), []
    interpolated = Slerp(indices, valid_rotations)(np.arange(len(rotations))).as_matrix()
    return interpolated, np.flatnonzero(~valid).tolist()


def format_diffposetalk_motion(expression, jaw_axis_angle, head_rotation_matrices):
    """Return filtered [expression(100), jaw-aa(3), head-aa(3)] motion.

    Inputs are frame-aligned SPECTRE/FLAME expression and jaw parameters plus
    6DRepNet rotation matrices. This mirrors DiffPoseTalk's public
    ``combine_mica_and_spectre.py`` and ``fix_pose_prediction.py`` steps.
    The style encoder excludes identity shape, so MICA shape is not an input.
    """
    expression = np.asarray(expression, dtype=np.float64)
    jaw = np.asarray(jaw_axis_angle, dtype=np.float64)
    head_matrices = np.asarray(head_rotation_matrices, dtype=np.float64)
    if expression.ndim != 2 or expression.shape[1] != 100:
        raise ValueError(f'Expected expression [T, 100], got {expression.shape}')
    n = len(expression)
    if n < 7 or jaw.shape != (n, 3) or head_matrices.shape != (n, 3, 3):
        raise ValueError('Need at least 7 aligned frames: jaw [T,3], head rotations [T,3,3]')
    if not all(np.isfinite(x).all() for x in (expression, jaw, head_matrices)):
        raise ValueError('Reconstruction contains NaN or infinity')
    if not np.allclose(np.swapaxes(head_matrices, 1, 2) @ head_matrices, np.eye(3), atol=1e-3):
        raise ValueError('Head pose contains non-orthonormal rotation matrices')
    if not np.allclose(np.linalg.det(head_matrices), 1.0, atol=1e-3):
        raise ValueError('Head pose matrices must have determinant +1')

    # Match DiffPoseTalk: remove jaw Y/Z rotation in intrinsic XYZ Euler
    # space, convert back to axis-angle, then Savitzky-Golay smooth.
    jaw_euler = Rotation.from_rotvec(jaw).as_euler('XYZ')
    jaw_euler[:, 1:] = 0
    jaw = Rotation.from_euler('XYZ', jaw_euler).as_rotvec()
    jaw = savgol_filter(jaw, 5, 2, axis=0)
    expression = savgol_filter(expression, 5, 2, axis=0)

    # DiffPoseTalk converts 6DRepNet's rotation matrices to axis-angle and
    # smooths the head pose with a 7-frame, degree-2 Savitzky-Golay filter.
    head = Rotation.from_matrix(head_matrices).as_rotvec()
    head = savgol_filter(head, 7, 2, axis=0)
    motion = np.concatenate((expression, jaw, head), axis=1).astype(np.float32)
    if not np.isfinite(motion).all():
        raise ValueError('Formatted motion contains NaN or infinity')
    return motion

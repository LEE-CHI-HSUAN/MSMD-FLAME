"""Read FLAME Head Tracker v4.1 fits in the MSMD motion convention."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def camera_to_head_rotation(camera_pose: np.ndarray) -> np.ndarray:
    """Convert saved (N, 6) camera poses to FLAME root axis-angle radians."""
    camera_pose = np.asarray(camera_pose)
    if camera_pose.ndim != 2 or camera_pose.shape[1] != 6 or not len(camera_pose):
        raise ValueError("Expected at least one camera pose with six values")
    if not np.isfinite(camera_pose).all():
        raise ValueError("Camera pose contains nonfinite values")

    # The tracker serializes (Y, X, Z) Euler angles in radians and composes
    # Rz @ Ry @ Rx. Its projection inverts camera-to-world after applying
    # camera-axis flips. With the same flips in a frontal camera, the vertex
    # rotation that preserves the fitted orientation is the camera inverse.
    camera_rotation = Rotation.from_euler("xyz", camera_pose[:, [1, 0, 2]])
    return camera_rotation.inv().as_rotvec().astype(np.float32)


def read_head_tracker_motion(
    directory: Path, frame_count: int
) -> dict[str, np.ndarray]:
    """Read complete numbered fits and assemble raw MSMD motion channels."""
    if frame_count < 1:
        raise ValueError("Frame count must be positive")
    paths = sorted(
        (path for path in directory.glob("*.npz") if path.stem.isdecimal()),
        key=lambda path: int(path.stem),
    )
    indices = np.array([int(path.stem) for path in paths], dtype=np.int64)
    if not np.array_equal(indices, np.arange(frame_count)):
        raise ValueError(
            f"{directory}: expected exactly frames 0 through {frame_count - 1}"
        )

    fields = {"exp": 100, "jaw_pose": 3, "head_pose": 3, "cam": 6}
    values = {name: [] for name in fields}
    for path in paths:
        with np.load(path, allow_pickle=False) as frame:
            for name, width in fields.items():
                value = frame[name].reshape(-1)
                if value.shape != (width,) or not np.isfinite(value).all():
                    raise ValueError(f"{path}: invalid {name}")
                values[name].append(value)
    if not np.allclose(values["head_pose"], 0, atol=1e-6):
        raise ValueError(
            f"{directory}: camera-only fitting requires zero FLAME head pose"
        )

    return {
        "indices": indices,
        "expression": np.asarray(values["exp"], dtype=np.float32),
        "jaw": np.asarray(values["jaw_pose"], dtype=np.float32),
        "head_rotation": camera_to_head_rotation(np.asarray(values["cam"])),
    }

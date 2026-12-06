"""Convert FLAME Head Tracker v4.1 output to inspectable motion candidates.

Camera rotations are converted from the tracker's world-to-view Euler angles.
They are not established as compatible with the MSMD training head poses.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def convert_tracker_frames(directory, n_frames, *, max_gap=0):
    """Return raw 106-channel candidates and conversion metadata.

    Tracker input must cover consecutive decoded frames, starting at zero.
    Interior missing runs up to max_gap are interpolated. Missing endpoint
    frames, duplicate indices, and longer gaps are errors.
    """
    if n_frames < 1 or max_gap < 0:
        raise ValueError('n_frames must be positive and max_gap nonnegative')
    directory = Path(directory)
    indexed = {}
    for path in directory.glob('*.npz'):
        if not path.stem.isdigit():
            continue
        index = int(path.stem)
        if index in indexed or index >= n_frames:
            raise ValueError(f'Duplicate or out-of-range frame index: {path.name}')
        indexed[index] = path
    if not indexed:
        raise ValueError('No detected faces or numeric tracker frame files found')
    if 0 not in indexed or n_frames - 1 not in indexed:
        raise ValueError('First or last frame is missing; refusing to extrapolate')
    valid = np.array(sorted(indexed), dtype=np.int64)
    missing = sorted(set(range(n_frames)) - set(indexed))
    gaps = np.diff(valid) - 1
    if len(gaps) and int(gaps.max()) > max_gap:
        raise ValueError(f'Missing frame run exceeds max_gap={max_gap}')
    expression, jaw, camera, shape, tracker_head_pose = [], [], [], [], []
    has_shape = has_head_pose = True
    for index in valid:
        with np.load(indexed[int(index)], allow_pickle=False) as data:
            for key in ('exp', 'jaw_pose', 'cam'):
                if key not in data:
                    raise ValueError(f'{indexed[int(index)]} is missing {key}')
            exp = np.asarray(data['exp'], dtype=np.float64).reshape(-1)
            j = np.asarray(data['jaw_pose'], dtype=np.float64).reshape(-1)
            cam = np.asarray(data['cam'], dtype=np.float64).reshape(-1)
            record_shape = 'shape' in data
            record_head_pose = 'head_pose' in data
            if record_shape:
                shape_value = np.asarray(data['shape'], dtype=np.float64).reshape(-1)
                if shape_value.shape != (300,):
                    raise ValueError(f'Invalid shape coefficient count in {indexed[int(index)]}')
                shape.append(shape_value)
            else:
                has_shape = False
            if record_head_pose:
                head_value = np.asarray(data['head_pose'], dtype=np.float64).reshape(-1)
                if head_value.shape != (3,):
                    raise ValueError(f'Invalid tracker head pose in {indexed[int(index)]}')
                tracker_head_pose.append(head_value)
            else:
                has_head_pose = False
            finite_arrays = [exp, j, cam]
            if record_shape:
                finite_arrays.append(shape_value)
            if record_head_pose:
                finite_arrays.append(head_value)
        if exp.shape != (100,) or j.shape != (3,) or cam.shape != (6,):
            raise ValueError(f'Invalid exp, jaw_pose or cam shape in {indexed[int(index)]}')
        if not all(np.isfinite(x).all() for x in finite_arrays):
            raise ValueError(f'Non-finite tracker output in {indexed[int(index)]}')
        expression.append(exp)
        jaw.append(j)
        camera.append(cam)
    expression = np.stack(expression)
    jaw = np.stack(jaw)
    camera = np.stack(camera)
    # Tracker exports [pitch, roll, yaw] after computing R = Rz(yaw) Ry(pitch) Rx(roll).
    camera_rot = Rotation.from_euler('xyz', camera[:, [1, 0, 2]])
    jaw_rot = Rotation.from_rotvec(jaw)
    if len(valid) == 1:
        head_all, jaw_all, exp_all = camera_rot.as_rotvec(), jaw, expression
    else:
        time = np.arange(n_frames)
        exp_all = np.stack([np.interp(time, valid, expression[:, col]) for col in range(100)], axis=1)
        head_all = Slerp(valid, camera_rot)(time).as_rotvec()
        jaw_all = Slerp(valid, jaw_rot)(time).as_rotvec()
        # Preserve measured axis-angle values, including equivalent nonprincipal rotations.
        jaw_all[valid] = jaw
    motion = np.concatenate((exp_all, jaw_all, head_all), axis=1).astype(np.float32)
    metadata = {
        'valid_frames': valid.tolist(), 'interpolated_frames': missing,
        'expression': 'FLAME 2020, 100 coefficients',
        'jaw': 'FLAME axis-angle, radians',
        'head': 'tracker world-to-view camera rotation as axis-angle, radians',
        'head_compatibility': 'unverified against checkpoint training data',
    }
    raw = {'valid_indices': valid, 'expression': expression, 'jaw_pose': jaw, 'camera': camera}
    if has_shape:
        raw['identity_shape'] = np.stack(shape)
    if has_head_pose:
        raw['tracker_head_pose'] = np.stack(tracker_head_pose)
    return motion, raw, metadata

"""Shared FLAME motion decoder and synchronized basis-scale comparison renderer."""
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

# Import the same FLAME loader and legacy pickle compatibility shims as inference.
from inference import FLAME, FLAMEConfig
from msmd.utils.mux_audio import mux_audio
from msmd.utils.preview_surface import surface_frames


@torch.inference_mode()
def decode(flame, physical, identity):
    """Decode physical [expression, jaw axis-angle, head YXZ degrees] channels."""
    head = Rotation.from_euler('YXZ', physical[:, 103:], degrees=True).as_rotvec()
    pose = np.column_stack((head, physical[:, 100:103]))
    exp = torch.as_tensor(physical[:, :100], device=identity.device).float()
    pose = torch.as_tensor(pose, device=identity.device).float()
    vertices = []
    for e, p in zip(exp.split(64), pose.split(64)):
        mesh, _, _ = flame(identity.expand(len(e), -1), e, p, return_lm2d=False, return_lm3d=False)
        vertices.append(mesh.cpu().numpy())
    result = np.concatenate(vertices)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite decoded vertices')
    return result


def render_comparison(meshes, faces, audio, fps, output):
    """Render corresponding neutral-head meshes with one camera and audio timeline."""
    output.parent.mkdir(parents=True, exist_ok=True)
    bounds_xy = [mesh[:, :, :2] * [1, -1] for mesh in meshes]
    bounds = (np.min([xy.min(axis=(0,1)) for xy in bounds_xy], axis=0),
              np.max([xy.max(axis=(0,1)) for xy in bounds_xy], axis=0))
    size = 512
    labels = ('Removed (0)', 'Original (1)', 'Doubled (2)')
    with TemporaryDirectory(dir=output.parent) as tmp:
        silent = Path(tmp) / 'silent.mp4'
        writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*'mp4v'), fps, (3*size,size+40))
        if not writer.isOpened():
            raise OSError('Cannot open video writer')
        try:
            streams = [surface_frames(mesh, faces, size, bounds=bounds) for mesh in meshes]
            for panels in zip(*streams, strict=True):
                frame = cv2.copyMakeBorder(np.hstack(panels),40,0,0,0,cv2.BORDER_CONSTANT,value=(28,28,28))
                for i,label in enumerate(labels):
                    cv2.putText(frame,label,(i*size+15,27),cv2.FONT_HERSHEY_SIMPLEX,0.7,(225,225,225),1,cv2.LINE_AA)
                writer.write(frame)
        finally:
            writer.release()
        candidate = Path(tmp) / 'comparison.mp4'
        mux_audio(silent,audio,candidate)
        cap = cv2.VideoCapture(str(candidate))
        try:
            for _ in range(len(meshes[0])):
                if not cap.read()[0]:
                    raise ValueError('Incomplete comparison video')
            if cap.read()[0]:
                raise ValueError('Unexpected extra comparison frame')
        finally:
            cap.release()
        candidate.replace(output)

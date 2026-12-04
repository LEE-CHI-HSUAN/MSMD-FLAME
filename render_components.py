"""Render the normalized components from an inference run with a shared camera.

Usage: python render_components.py RUN_DIR NEW_OUTPUT_DIR
Requires the FLAME 2020 assets, chumpy for the model pickle and PyAV for audio.
The right-hand panel displays the coefficient mean plus the style delta.
vertex_delta.npy stores combined minus primary vertices in FLAME coordinates,
including the generated global head pose.
"""
import argparse
from contextlib import ExitStack
import json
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


def render(run_dir, output, stats_path):
    meta = json.loads((run_dir / 'metadata.json').read_text())
    primary, style, combined = (np.load(run_dir / f'{key}.npy') for key in ('primary','style','combined'))
    expected = (meta['n_frames'], 106)
    if not all(x.shape == expected and np.isfinite(x).all() for x in (primary, style, combined)):
        raise ValueError(f'Expected finite motion arrays of shape {expected}')
    with np.load(stats_path) as stats:
        mean = np.concatenate((stats['exp_mean'], stats['pose_mean']))
        std = np.concatenate((stats['exp_std'], stats['pose_std']))
    primary_phys = mean + primary * std
    style_delta = style * std
    combined_phys = combined * std + mean
    np.testing.assert_allclose(primary_phys + style_delta, combined_phys, atol=1e-5, rtol=1e-5)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    shape = meta['shape_reference']
    identity = torch.as_tensor(np.zeros(100) if shape == 'all_zero' else np.load(shape),
                               device=device, dtype=torch.float32).reshape(1, 100)
    flame = FLAME(FLAMEConfig).to(device).eval()
    meshes = [decode(flame, x, identity) for x in (primary_phys, combined_phys, mean + style_delta)]
    # Share the same orthographic camera across every frame and every condition.
    bounds_xy = [mesh[:, :, :2] * [1, -1] for mesh in meshes]
    bounds = (np.min([xy.min(axis=(0,1)) for xy in bounds_xy], axis=0),
              np.max([xy.max(axis=(0,1)) for xy in bounds_xy], axis=0))
    size = 512
    names = ['primary', 'combined', 'mean_plus_style', 'comparison']
    labels = ['Primary (P)', 'Combined (P + C)', 'Mean + style delta']
    fps = meta['fps']
    faces = flame.faces_tensor.cpu().numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        bundle = work / 'result'
        bundle.mkdir()
        np.save(bundle / 'vertex_delta.npy', meshes[1] - meshes[0])
        with ExitStack() as stack:
            writers = []
            for name in names:
                dims = (3*size,size+40) if name == 'comparison' else (size,size)
                writer = cv2.VideoWriter(str(work / f'{name}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, dims)
                if not writer.isOpened():
                    raise OSError(f'Cannot open video writer for {name}')
                stack.callback(writer.release)
                writers.append(writer)
            streams = [surface_frames(mesh, faces, size, bounds=bounds) for mesh in meshes]
            for i, panels in enumerate(zip(*streams)):
                for writer, panel in zip(writers, panels):
                    writer.write(panel)
                frame = cv2.copyMakeBorder(np.hstack(panels), 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(28,28,28))
                for j, label in enumerate(labels):
                    cv2.putText(frame,label,(j*size+15,27),cv2.FONT_HERSHEY_SIMPLEX,0.7,(225,225,225),1,cv2.LINE_AA)
                writers[-1].write(frame)
                if (i+1) % 50 == 0:
                    print(f'Rendered {i+1}/{len(primary)}', flush=True)
        for name in names:
            mux_audio(work / f'{name}.mp4', meta['audio'], bundle / f'{name}.mp4')
        bundle.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--stats', type=Path, default=Path(__file__).resolve().with_name('coef_stats.npz'))
    args = parser.parse_args()
    render(args.run_dir, args.output_dir, args.stats)

#!/usr/bin/env python3
"""Estimate per-frame head rotation matrices with MediaPipe and 6DRepNet.

Install sixdrepnet in the reconstruction environment. The tool saves NaN
matrices for failed face detections; downstream motion preparation must either
reject them or explicitly interpolate short gaps.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def face_crop(frame, landmarks, padding=0.20):
    """Square crop around normalized MediaPipe face landmarks."""
    import numpy as np

    h, w = frame.shape[:2]
    points = np.asarray([[p.x * w, p.y * h] for p in landmarks], dtype=np.float32)
    if not np.isfinite(points).all():
        raise ValueError('Non-finite MediaPipe landmarks')
    lo, hi = points.min(axis=0), points.max(axis=0)
    side = float(max(hi[0] - lo[0], hi[1] - lo[1]) * (1 + 2 * padding))
    if side < 2:
        raise ValueError('Detected face crop is too small')
    cx, cy = (lo + hi) / 2
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Face crop falls outside the decoded frame')
    return frame[y1:y2, x1:x2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--face_landmarker', type=Path, required=True,
                        help='MediaPipe face_landmarker.task')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path,
                        help='Optional local 6DRepNet weights; omitted uses its official download/cache')
    parser.add_argument('--device', default='cuda' if __import__('torch').cuda.is_available() else 'cpu')
    parser.add_argument('--padding', type=float, default=0.20)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty')
    if not args.video.is_file():
        parser.error(f'Video not found: {args.video}')
    if not args.face_landmarker.is_file():
        parser.error(f'Face landmarker not found: {args.face_landmarker}')
    if not 0 <= args.padding < 1:
        parser.error('--padding must be in [0, 1)')

    # This process analyzes video only; MediaPipe's optional audio import is unused.
    import types
    sys.modules.setdefault('sounddevice', types.ModuleType('sounddevice'))

    import cv2
    import mediapipe as mp
    import numpy as np
    import torch
    from PIL import Image
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from sixdrepnet import SixDRepNet
    from msmd.preprocessing.video import open_video

    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA requested but torch.cuda.is_available() is false in this environment')
    gpu_id = int(args.device.split(':', 1)[1]) if args.device.startswith('cuda:') else (0 if args.device == 'cuda' else -1)
    cache_checkpoint = Path(torch.hub.get_dir()) / 'checkpoints/6DRepNet_300W_LP_AFLW2000.pth'
    checkpoint = args.checkpoint or (cache_checkpoint if cache_checkpoint.is_file() else None)
    pose_model = SixDRepNet(gpu_id=gpu_id, dict_path=str(checkpoint) if checkpoint else '')
    pose_model.model.eval()
    resolved_checkpoint = Path(checkpoint) if checkpoint else cache_checkpoint

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(args.face_landmarker)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    capture, info = open_video(args.video)
    rotations, failed = [], []
    index = 0
    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker, torch.no_grad():
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp_ms = round(index * 1000 / info.fps)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(image, timestamp_ms)
                if not result.face_landmarks:
                    rotations.append(np.full((3, 3), np.nan, dtype=np.float32))
                    failed.append(index)
                else:
                    crop = face_crop(frame, result.face_landmarks[0], args.padding)
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    tensor = pose_model.transformations(Image.fromarray(rgb)).unsqueeze(0)
                    if gpu_id >= 0:
                        tensor = tensor.cuda(gpu_id)
                    matrix = pose_model.model(tensor)[0].detach().cpu().numpy().astype(np.float32)
                    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
                        raise ValueError(f'Invalid 6DRepNet rotation at frame {index}')
                    rotations.append(matrix)
                index += 1
    finally:
        capture.release()
    if not index:
        parser.error('Video contains no decodable frames')
    if not rotations or len(failed) == index:
        parser.error('No face detected in any frame')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = args.output_dir / 'head_rotation_matrices.npy'
    np.save(matrix_path, np.stack(rotations))
    metadata = {
        'video': info.path, 'video_sha256': sha256(args.video),
        'original_fps': info.fps, 'reported_frames': info.reported_frames,
        'decoded_frames': index, 'failed_frames': failed,
        'detector': 'MediaPipe FaceLandmarker VIDEO mode',
        'landmarker_model': str(args.face_landmarker.resolve()),
        'landmarker_sha256': sha256(args.face_landmarker),
        'pose_estimator': '6DRepNet 300W-LP/AFLW2000',
        'pose_checkpoint': str(resolved_checkpoint.resolve()) if resolved_checkpoint.is_file() else 'official 6DRepNet download/cache (path unresolved)',
        'pose_checkpoint_sha256': sha256(resolved_checkpoint) if resolved_checkpoint.is_file() else None,
        'output': str(matrix_path.resolve()), 'output_shape': list(np.stack(rotations).shape),
        'rotation_convention': '6DRepNet rotation matrices; DiffPoseTalk converts these to axis-angle',
        'crop': {'square': True, 'landmark_padding_fraction': args.padding,
                 'resize': '6DRepNet official 224px resize/center-crop'},
        'device': args.device,
    }
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Estimated head pose in {index-len(failed)}/{index} frames; saved to {args.output_dir}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Prepare reconstructed FLAME motion and encode it with a trained MSMD checkpoint.

The video must already have per-frame 100D FLAME expression/jaw estimates in
``tracker_dir`` and 6DRepNet rotation matrices in ``head_rotations``. This
combines those stages, applies the public DiffPoseTalk formatting steps, then
uses the checkpoint's VAE2 style encoder.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--tracker_dir', type=Path, required=True,
                        help='Numbered FLAME Head Tracker frame files: 0.npz, 1.npz, ...')
    parser.add_argument('--head_rotations', type=Path, required=True,
                        help='6DRepNet rotation matrices [T,3,3], one matrix per decoded video frame')
    parser.add_argument('--model_dir', type=Path, required=True)
    parser.add_argument('--checkpoint', help='Checkpoint iteration; default loads latest')
    parser.add_argument('--stats', type=Path, help='Statistics override; default uses config path, then author-repo coef_stats.npz')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--style_mode', choices=('sample', 'mean'), default='sample')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_frames', type=int, default=100)
    parser.add_argument('--max_gap', type=int, default=0,
                        help='Maximum consecutive missing tracker/pose frames allowed for interpolation')
    args = parser.parse_args()
    if not args.video.is_file() or not args.head_rotations.is_file() or not args.tracker_dir.is_dir():
        parser.error('Video, tracker directory, and head rotation file must exist')
    if args.max_frames < 0 or args.max_gap < 0:
        parser.error('--max_frames and --max_gap must be nonnegative')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty')

    import numpy as np
    import torch
    from inference import load_model_and_style_encoder
    from msmd.preprocessing.diffposetalk_format import (
        format_diffposetalk_motion, interpolate_rotation_gaps,
    )
    from msmd.preprocessing.motion_preparation import load_statistics, prepare_motion, resample_motion
    from msmd.preprocessing.tracker_conversion import convert_tracker_frames
    from msmd.preprocessing.video import inspect_video
    from msmd.utils.style_encoding import encode_style

    video_info, frame_count = inspect_video(args.video)
    rotations = np.load(args.head_rotations, allow_pickle=False)
    if rotations.shape != (frame_count, 3, 3):
        raise ValueError(f'Expected {frame_count} head rotations [T,3,3], got {rotations.shape}')
    filled_rotations, pose_gaps = interpolate_rotation_gaps(rotations, max_gap=args.max_gap)
    tracker_motion, tracker_raw, tracker_metadata = convert_tracker_frames(
        args.tracker_dir, frame_count, max_gap=args.max_gap)
    # The converter's final 3 channels are its camera rotation. Discard them;
    # DiffPoseTalk uses a separately estimated 6DRepNet head rotation.
    motion_source_fps = format_diffposetalk_motion(
        tracker_motion[:, :100], tracker_motion[:, 100:103], filled_rotations)

    model, encoder, config = load_model_and_style_encoder(args.model_dir, args.checkpoint, args.device)
    if encoder.motion_coef_dim != 106:
        raise ValueError(f'This reconstruction adapter produces 106 channels; checkpoint expects {encoder.motion_coef_dim}')
    if config.fps <= 0 or config.n_motions <= 0:
        raise ValueError('Checkpoint must declare positive fps and n_motions')
    stats_path, stats_source, stats = load_statistics(config, args.stats)
    motion_25fps = resample_motion(motion_source_fps, video_info.fps, config.fps)
    normalized = prepare_motion(motion_25fps, input_kind='raw', expected_dim=106, stats=stats)
    before_truncation = len(normalized)
    max_supported = int(encoder.PE.pe.shape[1] - 1)
    frame_limit = args.max_frames if args.max_frames else max_supported
    if frame_limit > max_supported:
        raise ValueError(f'--max_frames={frame_limit} exceeds this encoder positional limit ({max_supported})')
    normalized = normalized[:frame_limit]
    raw_25fps = motion_25fps[:len(normalized)]
    if not len(normalized):
        raise ValueError('Reference produced no frames for the style encoder')

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    encoded = encode_style(
        encoder, torch.from_numpy(normalized).unsqueeze(0).to(args.device),
        mode=args.style_mode, save_intermediate=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_params = {
        'tracker_valid_indices': tracker_raw['valid_indices'],
        'expression': tracker_raw['expression'],
        'jaw_pose': tracker_raw['jaw_pose'],
        'tracker_camera': tracker_raw['camera'],
        'head_rotation_matrices': filled_rotations,
    }
    for key in ('identity_shape', 'tracker_head_pose'):
        if key in tracker_raw:
            raw_params[key] = tracker_raw[key]
    np.savez_compressed(args.output_dir / 'raw_flame_params.npz', **raw_params)
    np.save(args.output_dir / 'motion_raw.npy', raw_25fps)
    np.save(args.output_dir / 'motion_normalized.npy', normalized)
    np.save(args.output_dir / 'style_feature.npy', encoded['feature'][0].cpu().numpy())
    np.save(args.output_dir / 'style_mu.npy', encoded['mu'][0].cpu().numpy())
    np.save(args.output_dir / 'style_logvar.npy', encoded['logvar'][0].cpu().numpy())
    np.save(args.output_dir / 'intermediate_features.npy', encoded['intermediate'][0].cpu().numpy())

    checkpoint_dir = args.model_dir / 'checkpoints'
    checkpoint = checkpoint_dir / f'iter_{args.checkpoint}.pt' if args.checkpoint else sorted(checkpoint_dir.glob('iter_*.pt'))[-1]
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    channel_ranges = {}
    for name, slc in {'expression': slice(0, 100), 'jaw': slice(100, 103),
                      'head': slice(103, 106)}.items():
        raw_group = raw_25fps[:, slc]
        normalized_group = normalized[:, slc]
        channel_ranges[name] = {
            'raw_min': float(raw_group.min()), 'raw_max': float(raw_group.max()),
            'normalized_min': float(normalized_group.min()),
            'normalized_max': float(normalized_group.max()),
            'normalized_abs_gt_10': int(np.count_nonzero(np.abs(normalized_group) > 10)),
        }
    metadata = {
        'source_video': str(args.video.resolve()), 'source_video_sha256': sha256(args.video),
        'original_fps': video_info.fps, 'processed_fps': config.fps,
        'original_frames': frame_count, 'frames_before_truncation': before_truncation,
        'processed_frames': len(normalized), 'truncated_frames': before_truncation-len(normalized),
        'encoder_max_supported_frames': max_supported,
        'frame_interpolation': 'endpoint-aligned linear interpolation, matching dataset loader',
        'coefficient_dim': 106, 'coefficient_order': 'FLAME expression[100], jaw[3], head[3]',
        'channel_ranges': channel_ranges,
        'expression_jaw_backend': 'FLAME Head Tracker v4.1; expression/jaw fitted; camera pose discarded',
        'head_pose_backend': '6DRepNet rotation matrices converted by DiffPoseTalk axis-angle procedure',
        'head_pose_failed_frames_interpolated': pose_gaps,
        'tracker_failed_frames_interpolated': tracker_metadata['interpolated_frames'],
        'pose_formatting': 'DiffPoseTalk jaw-axis constraint, expression/jaw Savitzky-Golay(5,2), head axis-angle Savitzky-Golay(7,2)',
        'normalization': '(x-mean)/(std+1e-9)', 'statistics_source': stats_source,
        'statistics_path': str(stats_path.resolve()), 'statistics_sha256': sha256(stats_path),
        'statistics_match_warning': 'The repository-shipped statistics match dimensions; equality to the checkpoint-configured LMDB copy is unverified.' if 'LMDB statistics' not in stats_source else None,
        'style_encoder': type(encoder).__name__, 'style_dimension': int(encoded['feature'].shape[-1]),
        'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': sha256(checkpoint),
        'style_mode': args.style_mode, 'seed': args.seed, 'device': args.device,
        'intermediate': 'per-frame output_layers feature immediately before temporal mean pooling',
        'repository_commit': commit,
        'compatibility_status': 'experimental: expression estimator and checkpoint training distribution have not been compared on paired training data',
    }
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Encoded {len(normalized)} frames with {type(encoder).__name__}; saved outputs to {args.output_dir}')


if __name__ == '__main__':
    main()

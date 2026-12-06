#!/usr/bin/env python3
"""Encode motion using the existing MSMD checkpoint and style encoder."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--motion', type=Path)
    source.add_argument('--video', type=Path)
    p.add_argument('--motion_kind', choices=['raw', 'normalized'])
    p.add_argument('--pose_convention', help='Describe jaw/head rotation representation, units, and coordinate system')
    p.add_argument('--stats', type=Path,
                   help='Training statistics. Defaults to the checkpoint path if present, then the repository-shipped coef_stats.npz.')
    p.add_argument('--input_fps', type=float, help='Motion frame rate before resampling')
    p.add_argument('--model_dir', type=Path, required=True)
    p.add_argument('--checkpoint')
    p.add_argument('--output_dir', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--style_mode', choices=['sample', 'mean'], default='sample')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_frames', type=int, default=100, help='Explicit prefix limit; 0 disables truncation')
    p.add_argument('--save_intermediate', action='store_true')
    args = p.parse_args()
    if args.video:
        if not args.video.is_file():
            p.error(f'Video not found: {args.video}')
        from msmd.preprocessing.video import inspect_video
        info, decoded = inspect_video(args.video)
        p.error(f'Video decoded ({decoded} frames, {info.fps:.3f} fps; container reports {info.reported_frames} frames), '
                'but a checkpoint-compatible reconstruction backend is not available. See docs/STYLE_ENCODING.md.')
    if not args.motion.is_file():
        p.error(f'Motion not found: {args.motion}')
    if args.motion_kind is None or args.input_fps is None or args.input_fps <= 0:
        p.error('--motion_kind and a positive --input_fps are required')
    if args.max_frames < 0:
        p.error('--max_frames must be nonnegative')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error('Output directory must be empty to prevent mixing artifacts from different runs')
    import numpy as np
    import torch
    from inference import load_model_and_style_encoder
    from msmd.preprocessing.motion_preparation import load_statistics, prepare_motion, resample_motion
    from msmd.utils.style_encoding import encode_style

    ckpts = args.model_dir / 'checkpoints'
    paths = [ckpts / f'iter_{args.checkpoint}.pt'] if args.checkpoint else sorted(ckpts.glob('iter_*.pt'))
    if not paths or not paths[-1].is_file():
        raise FileNotFoundError(f'Checkpoint not found in {ckpts}')
    checkpoint = paths[-1]
    model, encoder, config = load_model_and_style_encoder(args.model_dir, args.checkpoint, args.device)
    if args.motion_kind == 'raw' and not getattr(config, 'use_normalization', False):
        raise ValueError('Checkpoint does not declare use_normalization; raw normalization is not verified for this configuration')
    motion = np.load(args.motion, allow_pickle=False)
    if args.motion_kind == 'raw' and not args.pose_convention:
        raise ValueError('Raw motion requires --pose_convention describing both pose representations and units')
    if args.motion_kind == 'normalized' and args.stats:
        raise ValueError('Do not supply --stats for normalized motion')
    stats_path = stats_source = stats = None
    if args.motion_kind == 'raw':
        stats_path, stats_source, stats = load_statistics(config, args.stats)
    original_frames = len(motion) if motion.ndim else 0
    motion = resample_motion(motion, args.input_fps, config.fps)
    prepared = prepare_motion(motion, input_kind=args.motion_kind, expected_dim=encoder.motion_coef_dim, stats=stats)
    frames_before = len(prepared)
    max_supported = int(encoder.PE.pe.shape[1] - 1)
    frame_limit = args.max_frames if args.max_frames else max_supported
    if frame_limit > max_supported:
        raise ValueError(f'--max_frames={frame_limit} exceeds this encoder positional limit ({max_supported})')
    prepared = prepared[:frame_limit]
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    result = encode_style(encoder, torch.from_numpy(prepared).unsqueeze(0).to(args.device), mode=args.style_mode, save_intermediate=args.save_intermediate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.motion_kind == 'raw':
        np.save(args.output_dir / 'motion_raw.npy', motion[:len(prepared)])
    np.save(args.output_dir / 'motion_normalized.npy', prepared)
    for key, filename in [('feature', 'style_feature'), ('mu', 'style_mu'), ('logvar', 'style_logvar'), ('intermediate', 'intermediate_features')]:
        if result[key] is not None:
            np.save(args.output_dir / f'{filename}.npy', result[key].squeeze(0).cpu().numpy())
    try:
        root = Path(__file__).resolve().parents[1]
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True).strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit, dirty = None, None
    metadata = {'source_motion': str(args.motion.resolve()), 'source_sha256': digest(args.motion), 'motion_kind': args.motion_kind,
                'original_fps': args.input_fps, 'processed_fps': config.fps, 'original_frames': original_frames,
                'resampled_frames': frames_before, 'processed_frames': len(prepared),
                'encoder_max_supported_frames': max_supported,
                'resampling': 'endpoint-aligned linear interpolation' if args.input_fps != config.fps else 'none',
                'truncated_frames': frames_before - len(prepared), 'padding': 0, 'coefficient_dim': prepared.shape[1],
                'coefficient_order': 'expression[100], jaw[3], head[3]' if args.motion_kind == 'raw' else 'caller-provided checkpoint-compatible order',
                'pose_convention': args.pose_convention or 'caller-provided checkpoint-compatible representation',
                'normalization': 'provided training statistics, (x-mean)/(std+1e-9)' if stats else 'caller-provided normalized motion',
                'statistics_source': stats_source,
                'statistics': str(stats_path.resolve()) if stats_path else None, 'statistics_sha256': digest(stats_path) if stats_path else None,
                'encoder': type(encoder).__name__, 'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': digest(checkpoint),
                'style_dimension': result['feature'].shape[-1], 'mode': args.style_mode, 'seed': args.seed,
                'intermediate': 'output_layers output immediately before temporal mean pooling' if args.save_intermediate else None,
                'repository_commit': commit, 'repository_dirty': dirty,
                'model_args_sha256': digest(args.model_dir / 'args.json'),
                'encoder_source_sha256': digest(Path(__file__).resolve().parents[1] / 'msmd/models/style_encoder.py'),
                'device': args.device}
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Encoded {len(prepared)} frames; saved to {args.output_dir}')


if __name__ == '__main__':
    main()

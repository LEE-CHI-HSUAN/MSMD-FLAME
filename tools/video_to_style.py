#!/usr/bin/env python3
"""Run video -> FLAME fit -> DiffPoseTalk formatting -> MSMD style encoding.

The FLAME Head Tracker and 6DRepNet stages run in an optional reconstruction
environment. The MSMD encoder runs in the active project environment.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def run(command):
    print('+ ' + ' '.join(map(str, command)), flush=True)
    subprocess.run([str(value) for value in command], check=True)


def main():
    root = Path(__file__).resolve().parents[1]
    local_hf_cache = root / 'pretrained_models/huggingface'
    if not os.environ.get('HF_HOME') and local_hf_cache.is_dir():
        os.environ['HF_HOME'] = str(local_hf_cache)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--tracker_root', type=Path, required=True,
                        help='Local clone of PeizhiYan/flame-head-tracker v4.1')
    parser.add_argument('--reconstruction_python', type=Path, required=True,
                        help='Python executable with tracker, PyTorch3D, MediaPipe, and 6DRepNet installed')
    parser.add_argument('--model_dir', type=Path, required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--flame_model', type=Path, default=root / 'pretrained_models/flame/generic_model.pkl')
    parser.add_argument('--landmark_embedding', type=Path, default=root / 'pretrained_models/flame/landmark_embedding.npy')
    parser.add_argument('--texture_model', type=Path, default=root / 'pretrained_models/flame/FLAME_albedo_from_BFM.npz')
    parser.add_argument('--face_landmarker', type=Path)
    parser.add_argument('--face_parser_checkpoint', type=Path)
    parser.add_argument('--template_mesh', type=Path)
    parser.add_argument('--pose_checkpoint', type=Path)
    parser.add_argument('--stats', type=Path,
                        help='Exact checkpoint training statistics; otherwise configured path then repo coef_stats.npz')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--style_mode', choices=('sample', 'mean'), default='sample')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_frames', type=int, default=100,
                        help='Reference prefix encoded by the checkpoint helper; 0 disables truncation')
    parser.add_argument('--max_gap', type=int, default=0,
                        help='Maximum bounded missing-frame run interpolated in tracker and pose outputs')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--no_realign', action='store_true')
    parser.add_argument('--deca_license_accepted', action='store_true',
                        help='Confirm DECA MPG terms were accepted for this non-commercial research use')
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f'Video not found: {args.video}')
    if not args.tracker_root.is_dir() or not args.reconstruction_python.is_file():
        parser.error('Provide an existing tracker clone and reconstruction Python executable')
    if not args.model_dir.is_dir():
        parser.error(f'MSMD model directory not found: {args.model_dir}')
    for path in (args.flame_model, args.landmark_embedding, args.texture_model):
        if not path.is_file():
            parser.error(f'FLAME asset not found: {path}')
    if args.max_frames < 0 or args.max_gap < 0 or args.batch_size < 1:
        parser.error('--max_frames/--max_gap must be nonnegative and --batch_size positive')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty; choose a new directory for this run')

    tracker_root = args.tracker_root.resolve()
    face_landmarker = args.face_landmarker or tracker_root / 'models/face_landmarker.task'
    face_parser = args.face_parser_checkpoint or tracker_root / 'models/79999_iter.pth'
    template_mesh = args.template_mesh or tracker_root / 'models/head_template.obj'
    deca_weights = tracker_root / 'models/deca_model.tar'
    for path in (face_landmarker, face_parser, template_mesh, deca_weights):
        if not path.is_file():
            parser.error(f'Reconstruction asset not found: {path}')
    if not args.deca_license_accepted:
        parser.error('The selected tracker uses DECA code/weights. After accepting DECA’s MPG license, rerun with --deca_license_accepted.')

    output = args.output_dir.resolve()
    work = output / '_work'
    tracker_output = work / 'tracker_frames'
    pose_output = work / 'head_pose'
    encoding_output = work / 'encoded'
    work.mkdir(parents=True, exist_ok=True)
    tracker_command = [
        args.reconstruction_python, root / 'tools/run_flame_tracker.py',
        '--tracker_root', tracker_root, '--video', args.video.resolve(),
        '--output_dir', tracker_output,
        '--flame_model', args.flame_model.resolve(),
        '--landmark_embedding', args.landmark_embedding.resolve(),
        '--texture_model', args.texture_model.resolve(),
        '--face_landmarker', face_landmarker.resolve(),
        '--face_parser_checkpoint', face_parser.resolve(),
        '--template_mesh', template_mesh.resolve(),
        '--device', args.device, '--batch_size', args.batch_size,
        '--deca_license_accepted',
    ]
    if args.no_realign:
        tracker_command.append('--no_realign')
    run(tracker_command)

    pose_command = [
        args.reconstruction_python, root / 'tools/extract_6drepnet_pose.py',
        '--video', args.video.resolve(), '--face_landmarker', face_landmarker.resolve(),
        '--output_dir', pose_output, '--device', args.device,
    ]
    if args.pose_checkpoint:
        pose_command.extend(['--checkpoint', args.pose_checkpoint.resolve()])
    run(pose_command)

    encode_command = [
        sys.executable, root / 'tools/encode_reconstructed_video.py',
        '--video', args.video.resolve(), '--tracker_dir', tracker_output,
        '--head_rotations', pose_output / 'head_rotation_matrices.npy',
        '--model_dir', args.model_dir.resolve(), '--output_dir', encoding_output,
        '--device', args.device, '--style_mode', args.style_mode,
        '--seed', args.seed, '--max_frames', args.max_frames,
        '--max_gap', args.max_gap,
    ]
    if args.checkpoint:
        encode_command.extend(['--checkpoint', args.checkpoint])
    if args.stats:
        encode_command.extend(['--stats', args.stats.resolve()])
    run(encode_command)

    output.mkdir(parents=True, exist_ok=True)
    for path in encoding_output.iterdir():
        path.replace(output / path.name)
    metadata_path = output / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    metadata['video_reconstruction'] = {
        'tracker': json.loads((tracker_output / 'metadata.json').read_text()),
        'head_pose': json.loads((pose_output / 'metadata.json').read_text()),
        'tracker_metadata_path': str((tracker_output / 'metadata.json').resolve()),
        'head_pose_metadata_path': str((pose_output / 'metadata.json').resolve()),
        'compatibility_note': 'The tensor convention and encoder are checkpoint-derived. Video reconstruction values have not been distribution-matched against the training LMDB.',
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Video encoded to {output}; inspect metadata.json for reconstruction provenance and compatibility caveat.')


if __name__ == '__main__':
    main()

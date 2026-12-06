#!/usr/bin/env python3
"""Run optional face tracking and save detections for inspection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True, help='MediaPipe face_landmarker.task')
    p.add_argument('--output_dir', type=Path, required=True)
    p.add_argument('--no_audio_import', action='store_true', help='Avoid importing unused PortAudio components in this video-only process')
    args = p.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        p.error('Output directory must be empty')
    if args.no_audio_import:
        import types
        # MediaPipe imports optional audio helpers even for a video-only task.
        sys.modules['sounddevice'] = types.ModuleType('sounddevice')
    import numpy as np
    from msmd.preprocessing.face_tracking import track_face_landmarks
    info, count, indices, landmarks, failed = track_face_landmarks(args.video, args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / 'face_landmarks.npz', frame_indices=indices, landmarks=landmarks)
    meta = {'video': info.path, 'video_sha256': digest(args.video),
            'fps': info.fps, 'reported_frames': info.reported_frames,
            'decoded_frames': count, 'detected_frames': len(indices), 'failed_frames': failed,
            'landmarker_model': str(args.model.resolve()), 'landmarker_sha256': digest(args.model),
            'mode': 'MediaPipe video tracking', 'coordinates': 'normalized image x, y and relative z',
            'timestamp_mode': 'frame index / reported fps; assumes constant frame rate'}
    (args.output_dir / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'Detected faces in {len(indices)}/{count} decoded frames; saved to {args.output_dir}')


if __name__ == '__main__':
    main()

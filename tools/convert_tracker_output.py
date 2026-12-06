#!/usr/bin/env python3
"""Export experimental FLAME Head Tracker output for inspection.

Tracker camera pose is not verified to match MSMD training head rotations.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from msmd.preprocessing.tracker_conversion import convert_tracker_frames
from msmd.preprocessing.video import inspect_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracker_dir', type=Path, required=True, help='Directory of numbered tracker frame .npz files')
    parser.add_argument('--video', type=Path, required=True, help='Video processed without frame subsampling')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--max_gap', type=int, default=0, help='Maximum number of interior missing frames to interpolate')
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty')
    info, frames = inspect_video(args.video)
    motion, raw, metadata = convert_tracker_frames(args.tracker_dir, frames, max_gap=args.max_gap)
    metadata.update({'video': info.path, 'fps': info.fps, 'timestamp_mode': 'frame index / reported fps; assumes constant frame rate',
                     'container_reported_frames': info.reported_frames,
                     'decoded_frames': frames, 'tracker_dir': str(args.tracker_dir.resolve()),
                     'backend': 'FLAME Head Tracker v4.1',
                     'warning': 'Experimental; checkpoint head convention, reconstruction distribution and normalization are unverified.'})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / 'raw_flame_params.npz', **raw)
    np.save(args.output_dir / 'motion_raw.npy', motion)
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Exported {len(motion)} frames to {args.output_dir}; checkpoint compatibility is unverified.')


if __name__ == '__main__':
    main()

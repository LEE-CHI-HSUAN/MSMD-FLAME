"""Run a tracker inside its own Python environment and export expression motion."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("spectre", "flame-head-tracker"))
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    video, output, assets = (
        args.video.resolve(),
        args.output.resolve(),
        args.assets.resolve(),
    )
    os.chdir(args.checkout.resolve())
    sys.path.insert(0, str(Path.cwd()))
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.backend == "spectre":
        from msmd.preprocessing.workers.spectre import run_spectre

        indices, expression, jaw = run_spectre(video, assets, args.device)
    else:
        from msmd.preprocessing.workers.head_tracker import run_head_tracker

        indices, expression, jaw = run_head_tracker(
            video, output.parent / "tracker", assets, args.device
        )
    np.savez_compressed(output, indices=indices, expression=expression, jaw=jaw)


if __name__ == "__main__":
    main()

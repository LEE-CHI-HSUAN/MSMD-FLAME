"""Export raw MSMD motion from numbered FLAME Head Tracker v4.1 fits."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from msmd.preprocessing.head_rotation import read_head_tracker_motion

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "fits", type=Path, help="directory containing numbered frame .npz files"
    )
    parser.add_argument(
        "--frame-count",
        type=int,
        required=True,
        help="decoded frame count of the tracked video",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new .npz file for raw motion"
    )
    args = parser.parse_args()

    try:
        motion = read_head_tracker_motion(args.fits, args.frame_count)
        with TemporaryDirectory(dir=args.output.parent) as work:
            archive = Path(work) / "motion.npz"
            np.savez_compressed(archive, **motion)
            args.output.hardlink_to(archive)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()

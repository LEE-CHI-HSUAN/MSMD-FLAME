"""Extract frame-aligned FLAME coefficients from a video."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from msmd.preprocessing.extraction import extract_coefficients
from msmd.preprocessing.tracker import CHANNELS, SubprocessTracker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--backend", choices=CHANNELS, required=True)
    for name in (
        "tracker-python",
        "tracker-root",
        "tracker-assets",
        "source-flame",
        "target-flame",
        "output",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--padding", choices=("zero", "mean"), default="zero")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    output = args.output.resolve()
    scratch = ROOT / "tmp"
    if output == scratch or not output.is_relative_to(scratch):
        parser.error("Choose a new output directory under ./tmp")
    tracker = SubprocessTracker(
        args.backend,
        args.tracker_root.resolve(),
        args.tracker_python.absolute(),
        args.tracker_assets.resolve(),
        args.device,
    )
    extract_coefficients(
        args.video.resolve(),
        output,
        tracker,
        args.source_flame.resolve(),
        args.target_flame.resolve(),
        ffmpeg=args.ffmpeg,
        stats_path=args.stats.resolve() if args.stats else None,
        padding=args.padding,
    )
    print(output)


if __name__ == "__main__":
    main()

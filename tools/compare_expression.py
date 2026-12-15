"""Compare SPECTRE and FLAME Head Tracker using MSMD and synchronized renders."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT))

from msmd.benchmark.comparison import compare_video
from msmd.benchmark.generation import SEED
from msmd.preprocessing.coefficients import load_stats
from msmd.preprocessing.video import FPS, execute


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    for flag in ("output", "model-dir", "stats", "flame-model", "flame-landmarks"):
        parser.add_argument(
            f"--{flag}", required=True, type=lambda value: Path(value).resolve()
        )
    backend_args = {
        "spectre": ("spectre-root", "spectre-python", "spectre-assets"),
        "flame-head-tracker": ("tracker-root", "tracker-python", "tracker-assets"),
    }
    for flags in backend_args.values():
        for flag in flags:
            parser.add_argument(
                f"--{flag}",
                type=lambda value: Path(value).absolute(),
            )
    parser.add_argument(
        "--backend",
        action="append",
        dest="backends",
        choices=("spectre", "flame-head-tracker"),
        help="Select a backend for isolated verification. Default runs both.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.backends = args.backends or ("spectre", "flame-head-tracker")
    for backend in args.backends:
        missing = [
            f"--{flag}"
            for flag in backend_args[backend]
            if getattr(args, flag.replace("-", "_")) is None
        ]
        if missing:
            parser.error(f"{backend} requires {', '.join(missing)}")
    args.videos = [video.resolve() for video in args.videos]
    output_root = ROOT / "tmp"
    if args.output == output_root or not args.output.is_relative_to(output_root):
        parser.error("Choose a new output directory under ./tmp")
    if len({video.stem for video in args.videos}) != len(args.videos):
        parser.error("Input video basenames must be unique")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the MSMD Python environment")
    execute(args.ffmpeg, "-version")
    from types import SimpleNamespace

    from inference import load_model_and_style_encoder
    from msmd.models.flame import FLAMEConfig
    from msmd.models.flame_utils import FLAME

    config = SimpleNamespace(**vars(FLAMEConfig))
    config.flame_model_path = str(args.flame_model)
    config.flame_lmk_embedding_path = str(args.flame_landmarks)
    bases = {"msmd": args.flame_model}
    weights = {}
    if "spectre" in args.backends:
        bases["spectre"] = args.spectre_root / "data/FLAME2020/generic_model.pkl"
        weights["spectre"] = args.spectre_assets / "spectre_model.tar"
    if "flame-head-tracker" in args.backends:
        bases["flame-head-tracker"] = (
            args.tracker_assets / "FLAME2020/generic_model.pkl"
        )
        weights.update(
            {
                "deca": args.tracker_root / "models/deca_model.tar",
                "mica": args.tracker_root / "models/mica.tar",
                "face_parser": args.tracker_assets / "79999_iter.pth",
                "face_landmarker": args.tracker_assets / "face_landmarker.task",
            }
        )
    mean, std = load_stats(args.stats)
    args.output.mkdir(parents=True)
    report = {
        "command": sys.argv,
        "seed": SEED,
        "fps": FPS,
        "stats": {"path": str(args.stats), "sha256": digest(args.stats)},
        "asset_hashes": {
            key: digest(path) for key, path in bases.items() if path.is_file()
        },
        "weight_hashes": {
            key: digest(path) for key, path in weights.items() if path.is_file()
        },
        "checkpoint_sha256": digest(args.model_dir / "checkpoints/iter_0180000.pt"),
        "training_compatibility": "Unverified pending checkpoint training stats and native motion comparison",
        "clips": {},
    }
    report_path = args.output / "report.json"
    try:
        model, encoder, model_config = load_model_and_style_encoder(
            args.model_dir, "0180000", args.device
        )
        if model_config.fps != FPS or model_config.style_enc_model_style != "vae2":
            raise ValueError("This benchmark requires the 25 fps VAE2 checkpoint")
        flame = FLAME(config, device=args.device).eval()
        for video in args.videos:
            clip_report = {"source_sha256": digest(video)}
            report["clips"][video.stem] = clip_report
            compare_video(
                args,
                video,
                model,
                encoder,
                model_config,
                flame,
                mean,
                std,
                bases,
                clip_report,
            )
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        if any("tracker_errors" in clip for clip in report["clips"].values()):
            raise RuntimeError(f"One or more tracker runs failed. See {report_path}")
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Run report: {report_path}", flush=True)


if __name__ == "__main__":
    main()

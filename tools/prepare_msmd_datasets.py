"""Reconstruct local CelebV-Text and RAVDESS clips and package MSMD datasets."""

import argparse
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice, zip_longest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import lmdb
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLE_RATE = 16000
DATASETS = {
    "celebv": (
        30,
        "FLAME_celebv-text",
        "processed_flame_param/flame_param_merged.lmdb",
        "processed_data_30fps_v3_keys",
    ),
    "ravdess": (
        25,
        "FLAME_ravdess",
        "processed_flame_param_ravdess_25fps.lmdb",
        "processed_flame_param_ravdess_25fps_keys",
    ),
}
SPEECH_ACTIONS = {"talk", "sing", "whisper", "read"}


class CelebVAnnotations(pickle.Unpickler):
    """Read the published tags, which consist of built-in data types."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(
            f"Unexpected object in annotation file: {module}.{name}"
        )


@dataclass(frozen=True)
class Clip:
    key: str
    group: str
    path: Path
    member: str | None = None

    def local_path(self, work):
        if self.member is None:
            return self.path
        video = work / "original.mp4"
        with (
            ZipFile(self.path) as archive,
            archive.open(self.member) as source,
            video.open("wb") as output,
        ):
            shutil.copyfileobj(source, output)
        return video


def split_for(dataset, group):
    if dataset == "ravdess":
        # Hold out one male and one female actor using the RAVDESS actor IDs.
        return "valid" if group in {"Actor_07", "Actor_18"} else "train"
    digest = hashlib.sha256(f"msmd-42:{group}".encode()).digest()
    return "valid" if int.from_bytes(digest[:4], "big") % 10 == 0 else "train"


def list_clips(dataset, args):
    if dataset == "celebv":
        manifest = json.loads(args.celebv_manifest.read_text())
        actions = None
        if args.celebv_annotations is not None:
            with args.celebv_annotations.open("rb") as source:
                actions = CelebVAnnotations(source).load()["act"]
        for path in sorted(args.celebv_clips.glob("*.mp4")):
            if actions is not None:
                tags = {row[0] for row in actions.get(path.stem, ())}
                if not tags.intersection(SPEECH_ACTIONS) or "eat" in tags:
                    continue
            yield Clip(path.name, manifest[path.name]["ytb_id"], path)
    else:
        for path in sorted(args.ravdess_archives.glob("Video_Speech_Actor_*.zip")):
            with ZipFile(path) as archive:
                names = sorted(archive.namelist())
            for name in names:
                member = PurePosixPath(name)
                if (
                    member.suffix.lower() == ".mp4"
                    and member.name.startswith("01-")
                    and member.parent.name.startswith("Actor_")
                ):
                    yield Clip(member.stem, member.parent.name, path, name)


def balanced_order(dataset, clips):
    splits = {"train": [], "valid": []}
    for clip in clips:
        splits[split_for(dataset, clip.group)].append(clip)
    for pair in zip_longest(splits["train"], splits["valid"]):
        yield from (clip for clip in pair if clip is not None)


def checked(cmd, *, timeout, **kwargs):
    return subprocess.run(
        cmd, check=True, capture_output=True, text=True, timeout=timeout, **kwargs
    ).stdout


def reconstruct(clip, fps, args, work):
    from msmd.preprocessing.head_rotation import read_head_tracker_motion

    video = work / "source.mp4"
    waveform = work / "audio.f32"
    source = clip.local_path(work)
    checked(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            source,
            "-map",
            "0:v:0",
            "-vf",
            f"fps={fps}:start_time=0",
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            "-threads",
            "2",
            video,
            "-map",
            "0:a:0",
            "-af",
            f"aresample={SAMPLE_RATE}:async=1:first_pts=0",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "f32le",
            waveform,
        ],
        timeout=180,
    )
    fps_count = int(
        checked(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                video,
            ],
            timeout=180,
        )
    )
    audio = np.fromfile(waveform, dtype="<f4")
    expected = round(fps_count * SAMPLE_RATE / fps)
    if fps_count < 2 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Clip has insufficient video frames or invalid audio")
    if abs(len(audio) - expected) > SAMPLE_RATE * 0.15:
        raise ValueError(
            f"Audio has {len(audio)} samples; expected {expected} for the video"
        )
    audio = np.pad(audio[:expected], (0, max(0, expected - len(audio))))

    log = work / "tracker.log"
    with log.open("w") as output:
        tracked = subprocess.run(
            [
                args.tracker_python,
                ROOT / "tools/fit_head_tracker_video.py",
                video,
                "--work",
                work / "fits",
                "--assets",
                args.tracker_assets,
                "--fps",
                str(fps),
                "--device",
                args.device,
            ],
            cwd=args.tracker_root,
            env=os.environ
            | {
                "PYTHONPATH": f"{args.tracker_root}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
                "PYTHONUNBUFFERED": "1",
            },
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=args.clip_timeout,
            check=False,
        )
    if tracked.returncode:
        raise ValueError(
            f"Tracker exited with {tracked.returncode}\n{log.read_text(errors='replace')[-4000:]}"
        )
    motion = read_head_tracker_motion(work / "fits" / video.stem, fps_count)
    if fps == DATASETS["celebv"][0]:
        head = Rotation.from_rotvec(motion["head_rotation"])
        if args.celebv_max_angle is not None:
            forward_alignment = head.apply([0, 0, 1])[:, 2]
            if np.any(forward_alignment < np.cos(np.deg2rad(args.celebv_max_angle))):
                raise ValueError(
                    f"Face angle exceeds {args.celebv_max_angle:g} degrees"
                )
        if args.celebv_max_pose_jump is not None:
            jumps = (head[1:] * head[:-1].inv()).magnitude()
            if np.any(jumps > np.deg2rad(args.celebv_max_pose_jump)):
                raise ValueError(
                    f"Head pose changes by more than {args.celebv_max_pose_jump:g} degrees between frames"
                )
    return {
        "exp_params": motion["expression"],
        "jaw_params": motion["jaw"],
        "head_rotation": motion["head_rotation"],
        "audio": audio,
        "source_group": clip.group,
    }


def atomic_write(path, write):
    with TemporaryDirectory(dir=path.parent) as work:
        temporary = Path(work) / path.name
        write(temporary)
        temporary.replace(path)


def save_dataset_metadata(datasets, output):
    total = 0
    sums = np.zeros(106, dtype=np.float64)
    squares = np.zeros(106, dtype=np.float64)
    for env, dataset in datasets:
        fps, relative, _, split_prefix = DATASETS[dataset]
        splits = {"train": [], "valid": []}
        with env.begin() as txn:
            for raw_key, value in txn.cursor():
                key = raw_key.decode()
                record = pickle.loads(value)
                split = split_for(dataset, record["source_group"])
                splits[split].append(key)
                if split != "train":
                    continue
                motion = np.concatenate(
                    [
                        record[field]
                        for field in ("exp_params", "jaw_params", "head_rotation")
                    ],
                    axis=1,
                ).astype(np.float64)
                if fps != 25:
                    source_times = np.linspace(0, 1, len(motion))
                    target_times = np.linspace(0, 1, round(len(motion) * 25 / fps))
                    motion = interp1d(source_times, motion, axis=0)(target_times)
                total += len(motion)
                sums += motion.sum(axis=0)
                squares += np.square(motion).sum(axis=0)
        directory = output / relative
        for suffix, keys in (
            ("", sorted(splits["train"] + splits["valid"])),
            ("_train", splits["train"]),
            ("_valid", splits["valid"]),
        ):
            path = directory / f"{split_prefix}{suffix}.txt"
            contents = "".join(f"{key}\n" for key in keys)
            atomic_write(path, lambda tmp, text=contents: tmp.write_text(text))
        print(
            f"{dataset}: {len(splits['train'])} train / {len(splits['valid'])} validation",
            flush=True,
        )
    if total:
        mean = sums / total
        std = np.sqrt(np.maximum(squares / total - mean**2, 0))
        std[std < 1e-9] = 1
        atomic_write(
            output / "coef_stats.npz",
            lambda tmp: np.savez(
                tmp,
                exp_mean=mean[:100],
                exp_std=std[:100],
                pose_mean=mean[100:],
                pose_std=std[100:],
            ),
        )


def pending_clips(dataset, args, env):
    clips = list(list_clips(dataset, args))
    if not clips:
        raise ValueError(f"No eligible source clips found for {dataset}")
    for clip in balanced_order(dataset, clips):
        with env.begin() as txn:
            if txn.get(clip.key.encode()) is None:
                yield dataset, clip


def fit_and_store(dataset, clip, args, env):
    with TemporaryDirectory(prefix=".fit-", dir=args.output) as work:
        record = reconstruct(clip, DATASETS[dataset][0], args, Path(work))
    with env.begin(write=True) as txn:
        txn.put(
            clip.key.encode(), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
        )
    return len(record["exp_params"])


def run_batch(args):
    wanted = DATASETS if args.dataset == "both" else (args.dataset,)
    if args.package_only:
        wanted = ()
    with ExitStack() as stack:
        lock = stack.enter_context((args.output / ".reconstruction.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        environments = {}
        for dataset, (_, relative, db, _) in DATASETS.items():
            path = args.output / relative / db
            if dataset in wanted or (path / "data.mdb").is_file():
                path.mkdir(parents=True, exist_ok=True)
                environments[dataset] = stack.enter_context(
                    lmdb.open(str(path), map_size=64 * 1024**3)
                )
        if not environments:
            raise ValueError(f"No reconstruction LMDBs found under {args.output}")
        log = stack.enter_context(
            (args.output / "reconstruction.jsonl").open("a", buffering=1)
        )
        jobs = [
            islice(pending_clips(dataset, args, environments[dataset]), args.limit)
            for dataset in wanted
        ]
        failures = 0
        try:
            for row in zip_longest(*jobs):
                for job in row:
                    if job is None:
                        continue
                    dataset, clip = job
                    print(f"{dataset} {clip.key}", flush=True)
                    entry = {"dataset": dataset, "key": clip.key, "group": clip.group}
                    try:
                        frames = fit_and_store(
                            dataset, clip, args, environments[dataset]
                        )
                        entry.update(status="ok", frames=frames)
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        subprocess.SubprocessError,
                    ) as exc:
                        failures += 1
                        details = getattr(exc, "stderr", None) or str(exc)
                        if isinstance(details, bytes):
                            details = details.decode(errors="replace")
                        entry.update(status="failed", error=details)
                        print(f"Failed {clip.key}: {details}", flush=True)
                    log.write(json.dumps(entry) + "\n")
        finally:
            save_dataset_metadata(
                [(env, dataset) for dataset, env in environments.items()], args.output
            )
        return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("both", *DATASETS), default="both")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--package-only",
        action="store_true",
        help="regenerate splits and shared coefficient statistics from existing LMDBs",
    )
    parser.add_argument("--tracker-root", type=Path)
    parser.add_argument("--tracker-python", type=Path)
    parser.add_argument("--tracker-assets", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--limit",
        type=int,
        help="attempt at most this many new clips from each dataset",
    )
    parser.add_argument(
        "--clip-timeout",
        type=int,
        default=7200,
        help="tracker time limit per clip in seconds",
    )
    parser.add_argument(
        "--celebv-clips", type=Path, default=ROOT / "data/celebv-text/clips"
    )
    parser.add_argument(
        "--celebv-manifest",
        type=Path,
        default=ROOT / "tmp/celebv-text-upstream/celebvtext_info.json",
    )
    parser.add_argument(
        "--celebv-annotations",
        type=Path,
        help="official CelebV-Text metadata pickle used to select speaking clips and exclude eating",
    )
    parser.add_argument(
        "--celebv-max-angle",
        type=float,
        help="reject clips with a reconstructed face angle above this value in degrees",
    )
    parser.add_argument(
        "--celebv-max-pose-jump",
        type=float,
        help="reject clips with a larger adjacent-frame rotation in degrees",
    )
    parser.add_argument("--ravdess-archives", type=Path, default=ROOT / "data/ravdess")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.clip_timeout < 1:
        parser.error("limit and clip timeout must be positive")
    if args.celebv_max_angle is not None and not 0 < args.celebv_max_angle <= 180:
        parser.error("CelebV face angle must be between 0 and 180 degrees")
    if (
        args.celebv_max_pose_jump is not None
        and not 0 < args.celebv_max_pose_jump <= 180
    ):
        parser.error("CelebV pose jump must be between 0 and 180 degrees")
    args.output = args.output.absolute()
    if not args.package_only:
        for name in ("tracker_root", "tracker_assets", "tracker_python"):
            path = getattr(args, name)
            if path is None or not path.exists():
                parser.error(
                    f"--{name.replace('_', '-')} must point to an existing path"
                )
            setattr(args, name, path.absolute())
    args.output.mkdir(parents=True, exist_ok=True)
    return run_batch(args)


if __name__ == "__main__":
    sys.exit(main())

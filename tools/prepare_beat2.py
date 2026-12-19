"""Package the BEAT2 English standard split as 25 fps MSMD motion and 16 kHz audio."""

import argparse
import csv
import fcntl
import hashlib
import json
import pickle
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import BadZipFile

import lmdb
import numpy as np
import soundfile as sf
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
REVISION = "8689ecb43513ba31964fd60e0ca69be02d3b0872"
SOURCE = f"https://huggingface.co/datasets/haiyangliu0/BEAT2/resolve/{REVISION}/beat_english_v2.0.0"
HEAD_CHAIN = (0, 3, 6, 9, 12, 15)
JAW = 22
MOTION_FPS = 25
AUDIO_RATE = 16000


def verify_model(smplx_path, vertex_ids_path, flame_path):
    # FLAME 2020's trusted model pickle contains Chumpy arrays with NumPy aliases.
    aliases = {
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    added = aliases.keys() - vars(np).keys()
    try:
        for name in added:
            setattr(np, name, aliases[name])
        with flame_path.open("rb") as source:
            flame = pickle.load(source, encoding="latin1")
    finally:
        for name in added:
            delattr(np, name)
    indices = np.load(vertex_ids_path, allow_pickle=False)
    target = np.asarray(flame["shapedirs"])[:, :, 300:400]
    with np.load(smplx_path, allow_pickle=False) as smplx:
        base = smplx["shapedirs"]
        if (
            indices.shape != (len(target),)
            or not np.issubdtype(indices.dtype, np.integer)
            or np.min(indices) < 0
            or np.max(indices) >= len(base)
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError("Invalid SMPL-X to FLAME vertex correspondence")
        np.testing.assert_array_equal(base[indices, :, 300:400], target)
        parents = smplx["kintree_table"][0]
        np.testing.assert_array_equal(parents[list(HEAD_CHAIN[1:])], HEAD_CHAIN[:-1])
        if parents[JAW] != HEAD_CHAIN[-1]:
            raise ValueError("Unexpected SMPL-X jaw parent")


def fetch(relative, cache):
    path = cache / relative
    if path.is_file():
        return path
    for attempt in range(3):
        try:
            with (
                TemporaryDirectory(dir=path.parent) as work,
                urlopen(f"{SOURCE}/{relative}", timeout=40) as response,
            ):
                downloaded = Path(work) / path.name
                with downloaded.open("wb") as target:
                    shutil.copyfileobj(response, target)
                expected = response.headers.get("Content-Length")
                if expected is not None and downloaded.stat().st_size != int(expected):
                    raise OSError(f"Incomplete transfer for {relative}")
                downloaded.replace(path)
            return path
        except HTTPError as exc:
            if exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt == 2:
                raise
        except (HTTPException, OSError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {relative}")


def read_splits(path):
    with path.open(newline="") as source:
        keys = [
            row["id"]
            for row in csv.DictReader(source)
            if row["type"] in {"train", "val", "test"}
        ]
    if len(set(keys)) != len(keys) or any(
        not re.fullmatch(r"\d+_\w+_0_\d+_\d+", key) for key in keys
    ):
        raise ValueError("Invalid or duplicate clip IDs in BEAT2 split manifest")
    speakers = sorted(
        {key.split("_", 1)[0] for key in keys},
        key=lambda speaker: hashlib.sha256(
            f"msmd-beat2-42:{speaker}".encode()
        ).digest(),
    )
    count = max(1, round(len(speakers) * 0.1))
    valid, test = set(speakers[:count]), set(speakers[count : 2 * count])
    splits = {"train": [], "valid": [], "test": []}
    for key in keys:
        speaker = key.split("_", 1)[0]
        split = "valid" if speaker in valid else "test" if speaker in test else "train"
        splits[split].append(key)
    return splits


def convert(motion_path, audio_path):
    with np.load(motion_path, allow_pickle=False) as motion:
        expression = motion["expressions"]
        pose = motion["poses"]
        source_fps = motion["mocap_frame_rate"].item()
        if motion["model"].item() != "smplx2020" or source_fps != 30:
            raise ValueError(f"Unexpected model or frame rate: {source_fps} fps")
    if (
        expression.ndim != 2
        or expression.shape[1] != 100
        or len(expression) < 2
        or pose.shape != (len(expression), 165)
        or not np.isfinite(expression).all()
        or not np.isfinite(pose).all()
    ):
        raise ValueError("Invalid BEAT2 expression or pose array")
    audio, rate = sf.read(audio_path, dtype="float32")
    if rate != AUDIO_RATE or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono 16 kHz audio")
    duration_delta = len(audio) / rate - len(expression) / source_fps
    if abs(duration_delta) > 0.5:
        raise ValueError(
            f"Audio and motion lengths differ by {duration_delta:.3f} seconds"
        )

    rotations = pose.reshape(-1, 55, 3)
    head = Rotation.identity(len(pose))
    for joint in HEAD_CHAIN:
        head = head * Rotation.from_rotvec(rotations[:, joint])
    jaw = Rotation.from_rotvec(rotations[:, JAW])
    source_times = np.arange(len(expression)) / source_fps
    samples_per_frame = rate // MOTION_FPS
    frames = min(
        ((len(expression) - 1) * MOTION_FPS) // source_fps + 1,
        len(audio) // samples_per_frame,
    )
    if frames < 2:
        raise ValueError("Fewer than two aligned motion frames")
    times = np.arange(frames) / MOTION_FPS
    return {
        "exp_params": interp1d(source_times, expression, axis=0)(times).astype(
            np.float32
        ),
        "jaw_params": Slerp(source_times, jaw)(times).as_rotvec().astype(np.float32),
        "head_rotation": Slerp(source_times, head)(times)
        .as_rotvec()
        .astype(np.float32),
        "audio": audio[: frames * samples_per_frame].copy(),
        "original_duration_delta": duration_delta,
    }


def prepare(key, cache):
    try:
        motion = fetch(f"smplxflame_30/{key}.npz", cache)
        audio = fetch(f"wave16k/{key}.wav", cache)
        return key, convert(motion, audio), None
    except (
        BadZipFile,
        HTTPException,
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
    ) as exc:
        return key, None, str(exc)


def publish(env, root, splits):
    sums = np.zeros(106, dtype=np.float64)
    squares = np.zeros(106, dtype=np.float64)
    frames = 0
    report = {"source_revision": REVISION, "stats_fps": MOTION_FPS, "splits": {}}
    with TemporaryDirectory(dir=root) as work, env.begin() as txn:
        staging = Path(work)
        for split, keys in splits.items():
            included = []
            duration = 0.0
            for key in keys:
                raw = txn.get(key.encode())
                if raw is None:
                    continue
                included.append(key)
                record = pickle.loads(raw)
                duration += len(record["audio"]) / AUDIO_RATE
                if split == "train":
                    fields = ("exp_params", "jaw_params", "head_rotation")
                    motion = np.concatenate(
                        [record[name] for name in fields], axis=1
                    ).astype(np.float64)
                    frames += len(motion)
                    sums += motion.sum(axis=0)
                    squares += np.square(motion).sum(axis=0)
            report["splits"][split] = {
                "clips": len(included),
                "available_clips": len(keys),
                "hours": duration / 3600,
                "speakers": sorted({key.split("_", 1)[0] for key in included}, key=int),
            }
            (staging / f"{split}.txt").write_text(
                "".join(f"{key}\n" for key in included)
            )
        if frames:
            mean = sums / frames
            std = np.sqrt(np.maximum(squares / frames - np.square(mean), 0))
            std[std < 1e-9] = 1
            np.savez(
                staging / "coef_stats.npz",
                exp_mean=mean[:100],
                exp_std=std[:100],
                pose_mean=mean[100:],
                pose_std=std[100:],
            )
        (staging / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        for path in staging.iterdir():
            path.replace(root / path.name)
    print(json.dumps(report, indent=2), flush=True)


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "raw"
    for relative in ("smplxflame_30", "wave16k"):
        (cache / relative).mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        splits = read_splits(fetch("train_test_split.csv", cache))
        with (
            lmdb.open(str(root / "motion.lmdb"), map_size=32 * 1024**3) as env,
            (root / "preparation.jsonl").open("a", buffering=1) as log,
        ):
            with env.begin() as txn:
                pending = {
                    split: [
                        key
                        for key in keys
                        if txn.get(key.encode()) is None
                        and (
                            not args.retry_downloads
                            or not (cache / f"smplxflame_30/{key}.npz").is_file()
                            or not (cache / f"wave16k/{key}.wav").is_file()
                        )
                    ][: args.limit]
                    for split, keys in splits.items()
                }
            jobs = [key for keys in pending.values() for key in keys]
            errors = 0
            try:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    batch_size = args.workers * 2
                    for offset in range(0, len(jobs), batch_size):
                        batch = jobs[offset : offset + batch_size]
                        results = list(
                            pool.map(lambda clip: prepare(clip, cache), batch)
                        )
                        with env.begin(write=True) as txn:
                            for key, record, _ in results:
                                if record is not None:
                                    txn.put(
                                        key.encode(),
                                        pickle.dumps(
                                            record, protocol=pickle.HIGHEST_PROTOCOL
                                        ),
                                    )
                        for key, record, error in results:
                            if record is None:
                                entry = {"key": key, "status": "failed", "error": error}
                                errors += 1
                            else:
                                entry = {
                                    "key": key,
                                    "status": "ok",
                                    "frames": len(record["exp_params"]),
                                    "original_duration_delta": record[
                                        "original_duration_delta"
                                    ],
                                }
                            log.write(json.dumps(entry) + "\n")
                        done = offset + len(batch)
                        print(
                            f"Processed {done}/{len(jobs)} clips, {errors} failed",
                            flush=True,
                        )
            finally:
                publish(env, root, splits)
    return int(errors > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smplx-model", type=Path, required=True)
    parser.add_argument("--vertex-map", type=Path, required=True)
    parser.add_argument(
        "--flame-model",
        type=Path,
        default=ROOT / "pretrained_models/flame/generic_model.pkl",
    )
    parser.add_argument(
        "--limit", type=int, help="attempt at most this many new clips per split"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--retry-downloads",
        action="store_true",
        help="retry clips missing a source file while skipping cached rejected pairs",
    )
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("worker count and limit must be positive")
    verify_model(args.smplx_model, args.vertex_map, args.flame_model)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

"""Orchestrate the benchmark independently of its CLI."""

import subprocess
import time

import numpy as np
import torch

from msmd.preprocessing.coefficients import prepare_motion
from msmd.preprocessing.extraction import track_video
from msmd.preprocessing.tracker import SubprocessTracker
from msmd.preprocessing.video import execute, prepare_video, read_frames

from .diagnostics import cases, mesh_diagnostics
from .generation import decode_motion, encode_and_generate
from .rendering import MeshRenderer, render_comparison


def compare_video(args, video, model, encoder, config, flame, mean, std, bases, report):
    import soundfile as sf

    out = args.output / video.stem
    out.mkdir()
    cfr = out / "source_25fps.mp4"
    audio_path = out / "source.wav"
    prepared = prepare_video(video, cfr, args.ffmpeg)
    execute(
        args.ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        video,
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        audio_path,
    )
    frames = read_frames(prepared.path)
    audio, rate = sf.read(audio_path, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError(f"Expected finite 16 kHz mono audio in {audio_path}")
    audio = torch.from_numpy(audio).unsqueeze(0).to(args.device)
    tracks = {}
    work_errors = {}
    for backend, checkout, python, assets in (
        ("spectre", args.spectre_root, args.spectre_python, args.spectre_assets),
        (
            "flame-head-tracker",
            args.tracker_root,
            args.tracker_python,
            args.tracker_assets,
        ),
    ):
        if backend not in args.backends:
            continue
        start = time.monotonic()
        export = out / backend / "native.npz"
        try:
            tracker = SubprocessTracker(backend, checkout, python, assets, args.device)
            track = track_video(
                tracker, prepared, export, bases[backend], args.flame_model
            )
            tracks[backend] = track
            report.setdefault("tracking", {})[backend] = {
                "frames": len(frames),
                "seconds": time.monotonic() - start,
                "revision": subprocess.check_output(
                    ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
                ).strip(),
            }
        except (
            ValueError,
            RuntimeError,
            AssertionError,
            OSError,
            subprocess.CalledProcessError,
        ) as error:
            work_errors[backend] = str(error)
    if work_errors:
        report["tracker_errors"] = work_errors

    shape = torch.zeros((1, 100), device=args.device)
    faces = flame.faces_tensor.cpu().numpy()
    renderer = MeshRenderer(flame.v_template.cpu().numpy(), faces)
    reference_embedding = reference_motion = None
    for name, expression, jaw, padding in cases(
        tracks.get("flame-head-tracker"), tracks.get("spectre")
    ):
        print(f"{video.stem}: generating and rendering {name}", flush=True)
        case = out / name
        case.mkdir()
        raw, normalized = prepare_motion(expression, jaw, mean, std, padding)
        generated, embedding = encode_and_generate(
            model, encoder, config, args.device, shape, normalized, audio
        )
        generated_raw = generated * std + mean
        tracked_mesh = decode_motion(raw, flame, shape, args.device)
        generated_mesh = decode_motion(generated_raw, flame, shape, args.device)
        np.savez_compressed(
            case / "meshes.npz",
            tracked=tracked_mesh,
            generated=generated_mesh,
            faces=faces,
        )
        for filename, value in (
            ("motion_raw", raw),
            ("motion_normalized", normalized),
            ("generated_normalized", generated),
            ("generated_raw", generated_raw),
            ("style_mu", embedding),
        ):
            np.save(case / f"{filename}.npy", value)
        tracked_mouth, tracked_speed = mesh_diagnostics(
            tracked_mesh, flame, args.device
        )
        generated_mouth, generated_speed = mesh_diagnostics(
            generated_mesh, flame, args.device
        )
        np.savez_compressed(
            case / "mesh_diagnostics.npz",
            tracked_mouth=tracked_mouth,
            generated_mouth=generated_mouth,
            tracked_speed=tracked_speed,
            generated_speed=generated_speed,
        )
        count = render_comparison(
            args.ffmpeg,
            case,
            frames,
            tracked_mesh,
            generated_mesh,
            audio_path,
            renderer,
        )
        if name == "tracker-100":
            reference_embedding, reference_motion = embedding, generated
        report.setdefault("cases", {})[name] = {
            "frames": count,
            "video": str((case / "comparison.mp4").relative_to(args.output)),
            "expression_abs_gt_10": int(
                np.count_nonzero(np.abs(normalized[:, :100]) > 10)
            ),
            "expression_normalized_min": float(normalized[:, :100].min()),
            "expression_normalized_max": float(normalized[:, :100].max()),
            "style_l2_from_tracker_100": float(
                np.linalg.norm(embedding - reference_embedding)
            )
            if reference_embedding is not None
            else None,
            "generated_rms_from_tracker_100": float(
                np.sqrt(np.mean((generated - reference_motion) ** 2))
            )
            if reference_motion is not None
            else None,
        }

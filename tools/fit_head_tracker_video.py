"""Run the v4.1 landmark fitter in the separately configured tracker environment."""

import argparse
from pathlib import Path

import numpy as np
import torch


def main():
    from tracker_video import track_video

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    settings = {
        "video_path": str(args.video),
        "save_path": str(args.work),
        "device": args.device,
        "batch_size": 8,
        "realign": True,
        "photometric_fitting": False,
        "optimize_fov": False,
        "result_img_size": 512,
        "original_fps": args.fps,
        "subsample_fps": args.fps,
    }
    for key, relative_path in {
        "mediapipe_face_landmarker_v2_path": "face_landmarker.task",
        "flame_model_path": "FLAME2020/generic_model.pkl",
        "flame_lmk_embedding_path": "landmark_embedding.npy",
        "tex_space_path": "FLAME_albedo_from_BFM.npz",
        "face_parsing_model_path": "79999_iter.pth",
        "template_mesh_file_path": "head_template.obj",
    }.items():
        settings[key] = str(args.assets / relative_path)
    # The tracker ships a MICA archive with NumPy metadata alongside the weights.
    numpy_types = [
        np.ndarray,
        np.dtype,
        (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        *(type(np.dtype(dtype)) for dtype in ("float32", "float64", "int32", "int64")),
    ]
    with torch.serialization.safe_globals(numpy_types):
        track_video(settings)


if __name__ == "__main__":
    main()

"""FLAME Head Tracker worker backend."""

import numpy as np


def run_head_tracker(video, work, assets, device):
    import torch
    from tracker_video import track_video

    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    settings = {
        "video_path": str(video),
        "save_path": str(work),
        "device": device,
        "batch_size": 8,
        "realign": True,
        "photometric_fitting": False,
        "optimize_fov": False,
        "result_img_size": 512,
        "original_fps": 25,
        "subsample_fps": 25,
    }
    for key, path in {
        "mediapipe_face_landmarker_v2_path": "face_landmarker.task",
        "flame_model_path": "FLAME2020/generic_model.pkl",
        "flame_lmk_embedding_path": "landmark_embedding.npy",
        "tex_space_path": "FLAME_albedo_from_BFM.npz",
        "face_parsing_model_path": "79999_iter.pth",
        "template_mesh_file_path": "head_template.obj",
    }.items():
        settings[key] = str(assets / path)
    # The upstream MICA archive contains NumPy arrays along with model weights.
    numpy_types = [
        np.ndarray,
        np.dtype,
        (np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
    ]
    numpy_types.extend(
        type(np.dtype(dtype)) for dtype in ("float32", "float64", "int32", "int64")
    )
    with torch.serialization.safe_globals(numpy_types):
        track_video(settings)
    frames = sorted((work / video.stem).glob("*.npz"), key=lambda item: int(item.stem))
    expression, jaw = [], []
    for path in frames:
        with np.load(path, allow_pickle=False) as frame:
            expression.append(frame["exp"].reshape(-1))
            jaw.append(frame["jaw_pose"].reshape(-1))
    return [int(path.stem) for path in frames], expression, jaw

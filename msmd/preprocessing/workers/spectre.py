"""SPECTRE worker backend."""

import cv2
import numpy as np


def run_spectre(video, assets, device):
    import torch
    from config import cfg
    from demo import crop_face
    from external.Visual_Speech_Recognition_for_Multiple_Languages.tracker.face_tracker import (
        FaceTracker,
    )
    from external.Visual_Speech_Recognition_for_Multiple_Languages.tracker.utils import (
        get_landmarks,
    )
    from skimage.transform import warp
    from src.spectre import SPECTRE

    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    weights = assets / "spectre_model.tar"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    tracker = FaceTracker(device=device)
    capture = cv2.VideoCapture(str(video))
    frames = []
    detections = {"bbox": [], "landmarks": [], "landmarks_scores": []}
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            boxes = tracker.face_detector(frame, rgb=False)
            landmarks, scores = tracker.landmark_detector(frame, boxes, rgb=False)
            detections["bbox"].append(boxes)
            detections["landmarks"].append(landmarks)
            detections["landmarks_scores"].append(scores)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    invalid = [
        index for index, boxes in enumerate(detections["bbox"]) if len(boxes) != 1
    ]
    if not frames or invalid:
        raise ValueError(
            f"SPECTRE requires one detected face per frame; invalid frames: {invalid}"
        )
    landmarks = get_landmarks(detections)
    if (
        landmarks is None
        or len(landmarks) != len(frames)
        or any(item is None for item in landmarks)
    ):
        raise ValueError("SPECTRE returned missing landmarks")
    crops = []
    for frame, points in zip(frames, landmarks):
        transform = crop_face(frame, points, scale=1.6)
        crops.append(
            warp(frame, transform.inverse, output_shape=(224, 224)).transpose(2, 0, 1)
        )
    cfg.pretrained_modelpath = str(weights)
    cfg.model.use_tex = False
    model = SPECTRE(cfg, device)
    model.eval()
    padded = [crops[0]] * 2 + crops + [crops[-1]] * 2
    expression, jaw = [], []
    with torch.inference_mode():
        for start in range(0, len(crops), 46):
            batch = torch.as_tensor(
                np.asarray(padded[start : start + 50]),
                dtype=torch.float32,
                device=device,
            )
            code, initial_expression, initial_jaw = model.encode(batch)
            expression.extend((code["exp"] + initial_expression)[2:-2].cpu().numpy())
            jaw.extend((code["pose"][..., 3:] + initial_jaw)[2:-2].cpu().numpy())
    return list(range(len(frames))), expression, jaw

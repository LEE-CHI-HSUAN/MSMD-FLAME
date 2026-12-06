"""Optional MediaPipe video-mode face tracking for reconstruction diagnostics."""
from pathlib import Path

import cv2
import numpy as np

from .video import open_video


def track_face_landmarks(video, model_path):
    """Return detected frame indices, landmark arrays, and frame metadata.

    Uses MediaPipe's video mode to retain temporal tracking. A missing face is
    represented by its absence from indices, never by fabricated landmarks.
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f'Face landmarker model not found: {model_path}')
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise ImportError('MediaPipe is required for optional face tracking') from exc
    capture, info = open_video(video)
    if info.fps > 1000:
        capture.release()
        raise ValueError('MediaPipe video timestamps require a frame rate at or below 1000 fps')
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    indices, landmarks, failed = [], [], []
    count = 0
    try:
        with vision.FaceLandmarker.create_from_options(options) as tracker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame is None or frame.shape != (info.height, info.width, 3):
                    raise ValueError(f'Invalid decoded frame {count}')
                timestamp_ms = round(count * 1000 / info.fps)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = tracker.detect_for_video(image, timestamp_ms)
                if result.face_landmarks:
                    points = np.asarray([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
                    if not np.isfinite(points).all():
                        raise ValueError(f'Non-finite landmarks in frame {count}')
                    indices.append(count)
                    landmarks.append(points)
                else:
                    failed.append(count)
                count += 1
    finally:
        capture.release()
    if not count:
        raise ValueError('Video contains no decodable frames')
    if not indices:
        raise ValueError('No faces detected in the video')
    if any(points.shape != landmarks[0].shape for points in landmarks):
        raise ValueError('Inconsistent landmark dimensions')
    return info, count, np.asarray(indices, dtype=np.int64), np.stack(landmarks), failed

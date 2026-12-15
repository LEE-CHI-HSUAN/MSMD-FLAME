"""Render synchronized source and mesh comparisons."""

import cv2
import numpy as np

from msmd.preprocessing.video import FPS, execute, read_frames

PANEL = 384


class MeshRenderer:
    def __init__(self, template, faces):
        self.faces = faces
        xy = template[:, :2]
        lower, upper = xy.min(0), xy.max(0)
        self.center = (lower + upper) / 2
        self.scale = (PANEL - 80) / np.max(upper - lower)

    def frame(self, vertices):
        canvas = np.full((PANEL, PANEL, 3), 24, dtype=np.uint8)
        xy = (vertices[:, :2] - self.center) * self.scale
        xy[:, 1] *= -1
        pixels = np.rint(xy + PANEL / 2).astype(np.int32)
        triangles = vertices[self.faces]
        normals = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        lengths = np.linalg.norm(normals, axis=1)
        light = np.abs(normals @ np.array([0.2, 0.4, 0.89])) / np.maximum(
            lengths, 1e-12
        )
        levels = (85 + 150 * light.clip(0, 1)).astype(int)
        for index in np.argsort(triangles[:, :, 2].mean(axis=1)):
            shade = int(levels[index])
            cv2.fillConvexPoly(canvas, pixels[self.faces[index]], (shade, shade, shade))
        return canvas


def source_panel(frame):
    height, width = frame.shape[:2]
    scale = PANEL / max(height, width)
    resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
    panel = np.full((PANEL, PANEL, 3), 24, dtype=np.uint8)
    y, x = (PANEL - resized.shape[0]) // 2, (PANEL - resized.shape[1]) // 2
    panel[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return panel


def render_comparison(ffmpeg, directory, frames, tracked, generated, audio, renderer):
    count = min(len(frames), len(tracked), len(generated))
    if not count or max(len(frames), len(tracked), len(generated)) - count > 1:
        raise ValueError(
            f"Motion/video frame mismatch: {len(tracked)}, {len(generated)}, {len(frames)}"
        )
    silent = directory / "comparison_silent.mp4"
    writer = cv2.VideoWriter(
        str(silent), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (PANEL * 3, PANEL)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {silent}")
    try:
        for frame, fit, output in zip(frames[:count], tracked, generated):
            panels = [source_panel(frame), renderer.frame(fit), renderer.frame(output)]
            for panel, title in zip(panels, ("Original", "Tracked", "MSMD")):
                cv2.putText(
                    panel,
                    title,
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            writer.write(np.concatenate(panels, axis=1))
    finally:
        writer.release()
    result = directory / "comparison.mp4"
    execute(
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        silent,
        "-i",
        audio,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-af",
        "apad",
        "-c:a",
        "aac",
        "-t",
        f"{count / FPS:.6f}",
        result,
    )
    if len(read_frames(result)) != count:
        raise RuntimeError(f"Comparison frame count changed during audio mux: {result}")
    silent.unlink()
    return count

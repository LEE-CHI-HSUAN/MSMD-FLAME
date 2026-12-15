"""Mesh motion diagnostics and comparison conditions."""

import numpy as np


def mesh_diagnostics(vertices, flame, device):
    import torch

    with torch.inference_mode():
        landmarks = (
            flame.seletec_3d68(torch.from_numpy(vertices).to(device)).cpu().numpy()
        )
    opening = np.linalg.norm(landmarks[:, 62] - landmarks[:, 66], axis=1)
    width = np.linalg.norm(landmarks[:, 48] - landmarks[:, 54], axis=1)
    speed = np.linalg.norm(np.diff(vertices, axis=0), axis=2).mean(axis=1)
    return opening / np.maximum(width, 1e-9), speed


def cases(track_100, spectre):
    if track_100 is not None:
        expression, jaw = track_100
        yield "tracker-100", expression, jaw, "mean"
        for padding in ("zero", "mean"):
            yield f"tracker-50-{padding}", expression[:, :50], jaw, padding
    if spectre is not None:
        for padding in ("zero", "mean"):
            yield f"spectre-50-{padding}", *spectre, padding

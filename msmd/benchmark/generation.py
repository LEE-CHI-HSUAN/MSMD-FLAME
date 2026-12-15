"""MSMD checkpoint inference and mesh decoding for the benchmark."""

import numpy as np
import torch

SEED = 42


def decode_motion(raw, flame, shape, device):
    from msmd.utils.common import coef_dict_to_vertices, get_coef_dict

    coeff = torch.from_numpy(raw).to(device).unsqueeze(0)
    with torch.inference_mode():
        values = get_coef_dict(coeff, shape, with_global_pose=False)
        vertices = coef_dict_to_vertices(values, flame, flame_batch_size=32)
    result = vertices[0].cpu().numpy()
    if result.shape != (len(raw), 5023, 3) or not np.isfinite(result).all():
        raise ValueError("Invalid FLAME vertices")
    return result


def encode_and_generate(model, encoder, config, device, shape, normalized, audio):
    from inference import infer_coefficients, infer_style_code

    condition = torch.from_numpy(normalized).unsqueeze(0).to(device)
    with torch.inference_mode():
        _, mu, _ = encoder(condition[:, :100])
        torch.manual_seed(SEED)
        style = infer_style_code(encoder, condition, config)
        torch.manual_seed(SEED)
        motion = infer_coefficients(
            model, config, audio, shape, style_feat=style, cfg_cond=[]
        )
    values = motion[0].cpu().numpy()
    embedding = mu[0].cpu().numpy()
    if values.ndim != 2 or values.shape[1] != 106 or not np.isfinite(values).all():
        raise ValueError("Invalid MSMD motion output")
    if embedding.shape != (256,) or not np.isfinite(embedding).all():
        raise ValueError("Invalid MSMD style mean")
    return values, embedding

"""
MSMD Inference Script

Run inference on a single audio file to generate FLAME motion coefficients.

Usage:
    python inference.py \
        --model_dir pretrained_models/checkpoints/MSMD \
        --audio path/to/audio.wav \
        --output output_coefficients.npy \
        --device cuda

The model_dir should contain:
    - args.json          (saved training arguments)
    - checkpoints/       (model checkpoint files, e.g. iter_XXXXXX.pt)
"""

import argparse
import copy
import gc
import json
import math
import os
import pickle as pkl
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

import msmd.options.dpt as dpt_options
import msmd.utils as utils
from msmd.models.diff_talking_head import get_difftalkinghead_model
from msmd.models.style_encoder import get_style_encoder
from msmd.models.flame import FLAME, FLAMEConfig
from msmd.models.common import load_args


# ---------------------------------------------------------------------------
# Compat shims for older libs (chumpy etc.)
# ---------------------------------------------------------------------------
import inspect
from collections import namedtuple
import numpy as _np

_aliases = [
    ('bool', _np.bool_),
    ('int', int),
    ('float', float),
    ('complex', complex),
    ('object', object),
    ('unicode', str),
    ('str', str),
]
for _name, _target in _aliases:
    if not hasattr(_np, _name):
        setattr(_np, _name, _target)

if not hasattr(inspect, 'getargspec'):
    def _shim_getargspec(func):
        fas = inspect.getfullargspec(func)
        ArgSpec = namedtuple('ArgSpec', 'args varargs keywords defaults')
        return ArgSpec(fas.args, fas.varargs, fas.varkw, fas.defaults)
    inspect.getargspec = _shim_getargspec


# ---------------------------------------------------------------------------
# Core inference helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def infer_style_code(style_enc, motion_coeff, model_args):
    """Extract style code from a motion coefficient sequence."""
    enc_style = getattr(model_args, 'style_enc_model_style', 'diffposetalk')
    if enc_style == 'vae2_with_lip_stats':
        return style_enc(motion_coeff[:, :100, :], {})
    elif enc_style is not None and enc_style[:3] == 'vae':
        result = style_enc(motion_coeff[:, :100, :])
        return result[0] if isinstance(result, tuple) else result
    else:
        return style_enc(motion_coeff[:, :100, :])


@torch.no_grad()
def infer_coefficients(
    model,
    args,
    audio: torch.Tensor,
    shape_coef: torch.Tensor,
    audio_unit: float = 640.0,
    style_feat=None,
    cfg_mode=None,
    cfg_cond=None,
    cfg_scale: float = 1.0,
    dynamic_threshold=None,
    *,
    return_components=False,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """
    Run autoregressive inference over the full audio sequence.

    Args:
        model:        Loaded DiffTalkingHead model (eval mode, on device).
        args:         Namespace from load_args (contains fps, n_motions, etc.).
        audio:        Float tensor of shape [1, audio_samples] at 16 kHz.
        shape_coef:   Float tensor of shape [1, 100] (FLAME shape coefficients).
        audio_unit:   Audio samples per motion frame (640 for 25 fps at 16 kHz).
        style_feat:   Style feature tensor or list of tensors.
        cfg_mode:     Classifier-free guidance mode (None to disable).
        cfg_cond:     CFG condition list ([] to disable).
        cfg_scale:    CFG scale factor.
        dynamic_threshold: Dynamic thresholding tuple or None.

    Returns:
        Motion tensor, or a dict of stitched primary, style, combined and alphas
        when return_components=True (requires the clean-component sampler).
    """
    clip_len = int(audio.shape[1] / 16000 * args.fps)
    stride = args.n_motions
    n_audio_samples = round(audio_unit * args.n_motions)
    n_subdivision = 1 if clip_len <= args.n_motions else math.ceil(clip_len / stride)
    n_padding_audio_samples = n_audio_samples * n_subdivision - audio.shape[1]
    n_padding_frames = math.ceil(n_padding_audio_samples / audio_unit) if n_padding_audio_samples > 0 else 0

    if n_padding_audio_samples > 0:
        audio = F.pad(audio, (0, n_padding_audio_samples), value=0)

    audio_feat = model.extract_audio_feature(audio, args.n_motions * n_subdivision)
    windows = {}
    prev_motion_feat = None
    prev_audio_feat = None
    noise = None

    for i in range(n_subdivision):
        if isinstance(style_feat, list):
            sf = style_feat[i]
        else:
            sf = style_feat

        start_idx = i * stride
        indicator = (
            torch.ones((audio_feat.shape[0], args.n_motions)).to(model.device)
            if args.use_indicator else None
        )
        if indicator is not None and i == n_subdivision - 1 and n_padding_frames > 0:
            indicator[:, -n_padding_frames:] = 0

        audio_in = audio_feat[:, start_idx:start_idx + args.n_motions]

        context = dict(indicator=indicator, cfg_mode=cfg_mode, cfg_cond=cfg_cond,
                       cfg_scale=cfg_scale, dynamic_threshold=dynamic_threshold)
        inputs = (audio_in, shape_coef, sf, prev_motion_feat, prev_audio_feat, noise)
        if return_components:
            motion_feat, noise, prev_audio_feat, parts = model.sample_separate(
                *inputs, **context, return_components=True)
        else:
            motion_feat, noise, prev_audio_feat = model.sample(*inputs, **context)
            parts = {'combined': motion_feat}

        # Carry the ordinary sampler output into the next window in both modes.
        prev_motion_feat = motion_feat[:, -args.n_prev_motions:].clone()
        prev_audio_feat = prev_audio_feat[:, -args.n_prev_motions:]
        valid = args.n_motions - (n_padding_frames if i == n_subdivision - 1 else 0)
        for name, value in parts.items():
            windows.setdefault(name, []).append(value[:, :valid])

    stitched = {name: torch.cat(values, dim=1) for name, values in windows.items()}
    return stitched if return_components else stitched['combined']


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_model_and_style_encoder(model_dir: Path, checkpoint: Optional[str], device: str):
    """
    Load DiffTalkingHead model and style encoder from an experiment directory.

    Args:
        model_dir:   Path to the experiment directory (contains args.json + checkpoints/).
        checkpoint:  Checkpoint iteration string (e.g. '0190000'). If None, loads latest.
        device:      'cuda' or 'cpu'.

    Returns:
        (model, style_enc, model_args)
    """
    model_args = load_args(model_dir)
    model = get_difftalkinghead_model(model_args).to(device)

    checkpoints_dir = model_dir / 'checkpoints'
    if checkpoint is not None:
        ckpt_path = checkpoints_dir / f'iter_{checkpoint}.pt'
    else:
        ckpt_files = sorted(checkpoints_dir.glob('iter_*.pt'))
        if not ckpt_files:
            raise FileNotFoundError(f'No checkpoints found in {checkpoints_dir}')
        ckpt_path = ckpt_files[-1]

    model_data = torch.load(ckpt_path, map_location=device, weights_only=False)

    enc_style = getattr(model_args, 'style_enc_model_style', 'diffposetalk')
    if enc_style is None:
        enc_style = 'diffposetalk'

    if enc_style == 'diffposetalk':
        style_enc_ckpt = getattr(model_args, 'style_enc_ckpt', None)
        if style_enc_ckpt and os.path.exists(style_enc_ckpt):
            enc_model_data = torch.load(style_enc_ckpt, map_location=device, weights_only=False)
        else:
            raise FileNotFoundError(
                f'Style encoder checkpoint not found: {style_enc_ckpt}\n'
                f'Pass --style_enc_ckpt explicitly or use a MSMD-style checkpoint.'
            )
        enc_model_args = utils.NullableArgs(enc_model_data['args'])
        style_enc = get_style_encoder(enc_model_args).to(device)
        style_enc.encoder.load_state_dict(enc_model_data['encoder'], strict=False)
        model.load_state_dict(model_data['model'])
    else:
        style_enc = get_style_encoder(model_args, enc_style).to(device)
        style_enc.load_state_dict(model_data['style_enc'])
        model.load_state_dict(model_data['model'])

    model.eval()
    style_enc.eval()
    return model, style_enc, model_args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='MSMD inference: audio → FLAME motion coefficients')
    parser.add_argument('--model_dir', type=str, required=True,
                        help='Path to experiment directory (contains args.json and checkpoints/)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint iteration string, e.g. "0190000". Defaults to latest.')
    parser.add_argument('--audio', type=str, required=True,
                        help='Path to input audio file (.wav at 16 kHz)')
    parser.add_argument('--shape_coef', type=str, default=None,
                        help='Path to .npy file containing shape coefficients [100,]. '
                             'If not provided, uses zeros (neutral shape).')
    parser.add_argument('--style_coef', type=str, default=None,
                        help='Path to .npy file with motion sequence to use as style reference '
                             '[T, coef_dim]. If not provided, infers from identity motion.')
    parser.add_argument('--output', type=str, default='output_coefficients.npy',
                        help='Output path for motion coefficients (.npy or .json)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--cfg_scale', type=float, default=1.0,
                        help='Classifier-free guidance scale (1.0 = disabled)')
    parser.add_argument('--audio_unit', type=float, default=640.0,
                        help='Audio samples per motion frame (default: 640 = 16000/25)')
    parser.add_argument('--components_dir', type=Path,
                        help='Write normalized components and metadata to a new run directory instead of --output.')
    parser.add_argument('--seed', type=int, help='Style seed; diffusion uses seed + 1. Defaults to 42 in component mode.')
    args = parser.parse_args()
    if args.components_dir is not None and args.components_dir.exists():
        parser.error('--components_dir must be a new directory')
    if args.components_dir is not None and args.seed is None:
        args.seed = 42

    device = args.device
    model_dir = Path(args.model_dir)

    # --- Load model ---
    print(f'Loading model from {model_dir}...')
    model, style_enc, model_args = load_model_and_style_encoder(model_dir, args.checkpoint, device)
    print('Model loaded.')

    # --- Load audio ---
    import soundfile as sf
    print(f'Loading audio from {args.audio}...')
    # Native-rate mono WAV is the baseline input. Keep librosa's resampling
    # and format handling for other inputs.
    try:
        info = sf.info(args.audio)
    except sf.LibsndfileError:
        info = None
    if info and info.samplerate == 16000 and info.channels == 1:
        audio_np, sr = sf.read(args.audio, dtype='float32')
    else:
        import librosa
        audio_np, sr = librosa.load(args.audio, sr=16000, mono=True)
    audio = torch.tensor(audio_np, dtype=torch.float32).unsqueeze(0).to(device)  # [1, T]
    print(f'Audio: {audio.shape[1]} samples ({audio.shape[1]/16000:.2f} s)')

    # --- Load shape coefficients ---
    if args.shape_coef is not None:
        shape_np = np.load(args.shape_coef)
        shape_coef = torch.tensor(shape_np, dtype=torch.float32).unsqueeze(0).to(device)
    else:
        print('No shape coefficients provided, using neutral (zeros).')
        shape_coef = torch.zeros(1, 100, dtype=torch.float32).to(device)

    # --- Compute style feature ---
    if args.seed is not None:
        torch.manual_seed(args.seed)
    if args.style_coef is not None:
        style_np = np.load(args.style_coef)  # [T, coef_dim]
        style_motion = torch.tensor(style_np, dtype=torch.float32).unsqueeze(0).to(device)  # [1, T, D]
        print(f'Using provided style reference: {style_motion.shape}')
        style_feat = infer_style_code(style_enc, style_motion, model_args)
    else:
        # Use a zero motion sequence as neutral style
        n_motions = model_args.n_motions
        coef_dim = getattr(model_args, 'coef_dim', getattr(model, 'motion_feat_dim', 67))
        style_motion = torch.zeros(1, n_motions, coef_dim, dtype=torch.float32).to(device)
        style_feat = infer_style_code(style_enc, style_motion, model_args)
        print('Using an all-zero style reference.')

    # --- Run inference ---
    if args.seed is not None:
        torch.manual_seed(args.seed + 1)
    print('Running inference...')
    with torch.no_grad():
        motion_coef = infer_coefficients(
            model=model,
            args=model_args,
            audio=audio,
            shape_coef=shape_coef,
            audio_unit=args.audio_unit,
            style_feat=style_feat,
            cfg_mode=None,
            cfg_cond=[],
            cfg_scale=args.cfg_scale,
            dynamic_threshold=None,
            return_components=args.components_dir is not None,
        )
    if args.components_dir is not None:
        run_dir = args.components_dir
        checkpoint = args.checkpoint or sorted((model_dir / 'checkpoints').glob('iter_*.pt'))[-1].stem.removeprefix('iter_')
        metadata = {
            'checkpoint': str((model_dir / 'checkpoints' / f'iter_{checkpoint}.pt').resolve()),
            'model_config': str((model_dir / 'args.json').resolve()),
            'audio': str(Path(args.audio).resolve()), 'audio_samples': audio.shape[1],
            'style_reference': str(Path(args.style_coef).resolve()) if args.style_coef else 'all_zero',
            'shape_reference': str(Path(args.shape_coef).resolve()) if args.shape_coef else 'all_zero',
            'style_seed': args.seed, 'diffusion_seed': args.seed + 1,
            'fps': model_args.fps, 'n_frames': motion_coef['combined'].shape[1],
            'window_frames': model_args.n_motions, 'audio_unit': args.audio_unit,
            'device': device, 'diffusion_steps': model.diffusion_sched.num_steps,
            'cfg_cond': [], 'cfg_scale': args.cfg_scale, 'dynamic_threshold': None,
        }
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=run_dir.parent) as staging:
            bundle = Path(staging) / 'run'
            bundle.mkdir()
            for name, value in motion_coef.items():
                np.save(bundle / f'{name}.npy', value.squeeze(0).cpu().numpy())
            (bundle / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            bundle.rename(run_dir)
        print(f'Saved {metadata["n_frames"]} frames of components to {run_dir}')
        return
    print(f'Generated motion coefficients: {motion_coef.shape}')

    # --- Save output ---
    output_path = Path(args.output)
    result = motion_coef.squeeze(0).cpu().numpy()  # [n_frames, coef_dim]

    if output_path.suffix == '.json':
        with open(output_path, 'w') as f:
            json.dump({'motion_coeff': result.tolist(), 'n_frames': result.shape[0]}, f)
    else:
        np.save(output_path, result)

    print(f'Saved to {output_path}  [{result.shape[0]} frames × {result.shape[1]} dims]')

    # Cleanup
    del audio, shape_coef, style_feat, motion_coef
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == '__main__':
    main()

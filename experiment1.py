"""Measure the final-step style basis contribution on five dynamic references."""
import argparse
import csv
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))

from huggingface_hub import try_to_load_from_cache
from inference import infer_coefficients, infer_style_code, load_model_and_style_encoder

REFERENCE_IDS = ('andor_angry', 'lighthouse_sad', 'shaq_smirk', 'tga_happy', 'thebear_neutral')
OUTPUT = ROOT / 'results'


def load_references(directory):
    with np.load(ROOT / 'coef_stats.npz') as stats:
        mean = np.concatenate((stats['exp_mean'], stats['pose_mean']))
        std = np.concatenate((stats['exp_std'], stats['pose_std']))
    if (mean.shape != (106,) or std.shape != (106,) or not np.isfinite([mean, std]).all()
            or np.any(std < 0)):
        raise ValueError('Invalid coefficient statistics')

    references = {}
    for name in REFERENCE_IDS:
        path = directory / f'{name}.npy'
        if not path.is_file():
            path = directory / name / 'x_style_raw.npy'
        raw = np.load(path, allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] != 106 or len(raw) < 100 or raw.dtype.kind != 'f':
            raise ValueError(f'{path}: expected floating-point (T, 106) with at least 100 frames')
        raw = raw[:100]
        if not np.isfinite(raw).all() or np.all(raw == raw[0]):
            raise ValueError(f'{path}: expected a finite dynamic reference')
        normalized = ((raw - mean) / (std + 1e-9)).astype(np.float32)
        if not np.isfinite(normalized).all():
            raise ValueError(f'{path}: normalization produced nonfinite values')
        references[name] = normalized
    return references


@torch.inference_mode()
def measure(references):
    weights = try_to_load_from_cache('facebook/hubert-base-ls960', 'pytorch_model.bin')
    if not isinstance(weights, str):
        raise FileNotFoundError('Expected pretrained HuBERT weights in the local cache')
    model, encoder, args = load_model_and_style_encoder(
        ROOT / 'pretrained_models/checkpoints/MSMD', '0180000', 'cuda',
        hubert_model_dir=Path(weights).parent)
    if (type(model).__name__, model.target, model.motion_feat_dim, args.n_motions, args.fps) != (
            'DiffTalkingHead_static_dynamic_celebv_text_k_basis', 'sample', 106, 100, 25):
        raise ValueError('Unexpected checkpoint configuration')
    wav, rate = sf.read(ROOT / 'data/baseline/FAST.wav', dtype='float32')
    if wav.ndim != 1 or rate != 16000 or len(wav) < 640:
        raise ValueError('Expected a 16 kHz mono WAV with at least one valid frame')
    audio = torch.from_numpy(wav).cuda()[None]
    identity = torch.zeros(1, 100, device='cuda')
    expected = (1, len(wav) * args.fps // rate, 106)
    rows = []
    for name, reference in references.items():
        torch.manual_seed(42)
        style = infer_style_code(encoder, torch.from_numpy(reference).cuda()[None], args)
        torch.manual_seed(43)
        motion, primary, contribution, combined = infer_coefficients(
            model, args, audio, identity, style_feat=style, cfg_cond=[], return_components=True)
        if any(x.shape != expected or not x.isfinite().all()
               for x in (motion, primary, contribution, combined)):
            raise ValueError(f'{name}: invalid sampled motion or final prediction')
        p, c, total, final = (x[0, :, :100] for x in (primary, contribution, combined, motion))
        torch.testing.assert_close(p + c, total, rtol=0, atol=0, msg=f'{name}: P + C mismatch')
        torch.testing.assert_close(total, final, rtol=1e-5, atol=1e-6,
                                   msg=f'{name}: combined prediction differs from sampled motion')
        p_norm = torch.linalg.matrix_norm(p.double(), ord='fro').item()
        c_norm = torch.linalg.matrix_norm(c.double(), ord='fro').item()
        denominator = p_norm + c_norm
        rows.append(dict(reference_id=name, P_norm=p_norm, C_norm=c_norm,
                         r=c_norm / denominator if denominator else math.nan))
        print(f'{name}: {expected[1]} verified frames', flush=True)
    return rows


def write_results(rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'ratio.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=('reference_id', 'P_norm', 'C_norm', 'r'))
        writer.writeheader()
        writer.writerows(rows)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="360" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="30">Relative magnitude of the explicit style basis (r)</text>',
    ]
    for tick in range(6):
        y = 285 - 45 * tick
        parts.append(f'<path d="M65 {y} H860" stroke="#ddd"/>'
                     f'<text x="25" y="{y+5}">{tick/5:.1f}</text>')
    for index, row in enumerate(rows):
        x = 141 + 156 * index
        value = row['r']
        height = 225 * value if math.isfinite(value) else 0
        label = f'{value:.4f}' if math.isfinite(value) else 'undefined'
        parts.append(f'<rect x="{x-35}" y="{285-height}" width="70" height="{height}" fill="#286890"/>')
        parts.append(f'<text x="{x}" y="{278-height}" text-anchor="middle">{label}</text>')
        parts.append(f'<text x="{x}" y="311" text-anchor="middle">{row["reference_id"]}</text>')
    (OUTPUT / 'ratio.svg').write_text('\n'.join(parts + ['</svg>']), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['run'], default='run')
    parser.add_argument('--references', type=Path, default=ROOT / 'face',
                        help='Directory of raw references (default: face/)')
    args = parser.parse_args()
    write_results(measure(load_references(args.references)))


if __name__ == '__main__':
    main()

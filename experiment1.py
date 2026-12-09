"""Measure the final-step style basis contribution on five dynamic references."""
import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))

from huggingface_hub import try_to_load_from_cache
from inference import infer_coefficients, infer_style_code, load_model_and_style_encoder

REFERENCE_IDS = ('andor_angry', 'lighthouse_sad', 'shaq_smirk', 'tga_happy', 'thebear_neutral')
OUTPUT = ROOT / 'results'
SEED_PAIRS = [(42, 43), (100, 101), (200, 201), (300, 301), (400, 401)]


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
    for style_seed, diffusion_seed in SEED_PAIRS:
        print(f"Seeds {style_seed}, {diffusion_seed}", flush=True)
        for name, reference in references.items():
            torch.manual_seed(style_seed)
            style = infer_style_code(encoder, torch.from_numpy(reference).cuda()[None], args)
            torch.manual_seed(diffusion_seed)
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
            rows.append(dict(reference_id=name, style_seed=style_seed, diffusion_seed=diffusion_seed,
                             P_norm=p_norm, C_norm=c_norm,
                             r=c_norm / denominator if denominator else math.nan))
            print(f'{name}: {expected[1]} verified frames', flush=True)
    return rows


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def write_results(raw_rows, output):
    rows = []
    for name in REFERENCE_IDS:
        trials = [row for row in raw_rows if row['reference_id'] == name]
        summary = dict(reference_id=name)
        for metric in ('P_norm', 'C_norm', 'r'):
            values = np.array([row[metric] for row in trials], dtype=np.float64)
            # A zero denominator leaves r undefined for that trial and its five-trial summary.
            summary[f'{metric}_mean'] = float(values.mean())
            summary[f'{metric}_std'] = float(values.std(ddof=1))
        rows.append(summary)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="360" font-family="sans-serif">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="30">Relative style basis magnitude (r), mean +/- 1 SD</text>',
    ]
    finite_rows = [row for row in rows if math.isfinite(row['r_mean'])]
    lower = min([0.0] + [row['r_mean'] - row['r_std'] for row in finite_rows])
    upper = max([1.0] + [row['r_mean'] + row['r_std'] for row in finite_rows])
    scale = 225 / (upper - lower)
    zero = 285 + lower * scale
    for tick in range(6):
        y = 285 - 45 * tick
        value = lower + (upper - lower) * tick / 5
        parts.append(f'<path d="M65 {y} H860" stroke="#ddd"/>'
                     f'<text x="20" y="{y+5}">{value:.2f}</text>')
    for index, row in enumerate(rows):
        x = 141 + 156 * index
        value = row['r_mean']
        if math.isfinite(value):
            height = value * scale
            y = zero - height
            spread = row['r_std'] * scale
            parts.append(f'<rect x="{x-35}" y="{y}" width="70" height="{height}" fill="#286890"/>')
            parts.append(f'<path d="M{x} {y-spread} V{y+spread} M{x-5} {y-spread} h10 '
                         f'M{x-5} {y+spread} h10" stroke="#222" fill="none"/>')
            label = f'{value:.4f}'
            label_y = y - spread - 7
        else:
            label, label_y = 'undefined', zero - 7
        parts.append(f'<text x="{x}" y="{label_y}" text-anchor="middle">{label}</text>')
        parts.append(f'<text x="{x}" y="311" text-anchor="middle">{row["reference_id"]}</text>')

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix='.task1-') as temporary:
        staged = Path(temporary)
        write_csv(staged / 'ratio_raw.csv', raw_rows)
        write_csv(staged / 'ratio.csv', rows)
        (staged / 'ratio.svg').write_text('\n'.join(parts + ['</svg>']), encoding='utf-8')
        for file in staged.iterdir():
            file.replace(output / file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['run'], default='run')
    parser.add_argument('--references', type=Path, default=ROOT / 'face',
                        help='Directory of raw references (default: face/)')
    args = parser.parse_args()
    write_results(measure(load_references(args.references)), OUTPUT)


if __name__ == '__main__':
    main()

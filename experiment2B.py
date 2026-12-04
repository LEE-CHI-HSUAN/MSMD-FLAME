"""Compare five centered Surprise blocks against pure Neutral and Surprise."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from experiment2A import ROOT, REFS, HubertModel, inference, decode

PROPORTIONS = (0, 10, 50, 90, 100)
OUTPUT = ROOT / 'experimental_data/task2/2B_expression_proportion'


def read_frame(path, space, mean, std):
    x = np.load(path, allow_pickle=False)
    if x.shape != (1, 106) or x.dtype.kind != 'f' or not np.isfinite(x).all():
        raise ValueError(f'{path}: expected one finite floating-point frame (1, 106)')
    if space == 'raw':
        x = (x - mean) / (std + 1e-9)
    x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f'{path}: nonfinite converted frame')
    return x


def reference(neutral, surprise, proportion):
    result = np.repeat(neutral, 100, axis=0)
    start = (100 - proportion) // 2
    result[start:start + proportion] = surprise
    return result


def write_results(out, name, rows, columns, ylabel):
    with (out / 'csv' / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    ymax = max(r[col] for r in rows for col in columns) or 1
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="810" height="370" font-family="sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="20" y="28">{ylabel} | {rows[0]["source_mode"]}</text>']
    for tick in range(5):
        y = 286 - 54 * tick
        parts.append(f'<path d="M72 {y} H660" stroke="#ddd"/><text x="8" y="{y+5}">{ymax*tick/4:.3f}</text>')
    for p in PROPORTIONS:
        parts.append(f'<text x="{80+5.7*p}" y="311" text-anchor="middle">{p}</text>')
    parts.append('<text x="282" y="345">Surprise proportion (%)</text>')
    for i, (col, color, label) in enumerate(zip(columns, ('#2067a6', '#ad4919'), ('to Neutral', 'to Surprise'))):
        points = []
        for row in rows:
            x = 80 + 5.7 * row['proportion']
            y = 286 - 216 * row[col] / ymax
            points.append(f'{x},{y}')
            parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        parts.append(f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-width="2" fill="none"/>')
        parts.append(f'<text x="683" y="{82+26*i}" fill="{color}">{label}</text>')
    (out / 'plots' / f'{name}.svg').write_text('\n'.join(parts + ['</svg>']), encoding='utf-8')


@torch.inference_mode()
def run(out, paths, space, mode):
    with np.load(ROOT / 'coef_stats.npz') as stats:
        mean, std = [np.concatenate((stats['exp_'+k], stats['pose_'+k])) for k in ('mean','std')]
    neutral, surprise = [read_frame(path, space, mean, std) for path in paths]
    cache = ROOT / '.cache/huggingface/hub/models--facebook--hubert-base-ls960'
    snapshot = cache / 'snapshots' / (cache / 'refs/main').read_text().strip()
    loader = HubertModel.from_pretrained
    with patch.object(HubertModel, 'from_pretrained', side_effect=lambda _, **kw: loader(str(snapshot), **kw)):
        model, encoder, config = inference.load_model_and_style_encoder(ROOT / 'pretrained_models/checkpoints/MSMD', '0180000', 'cuda')
    assert config.style_enc_model_style == 'vae2' and config.n_motions == 100 and config.fps == 25
    wav, rate = sf.read(ROOT / 'data/baseline/FAST.wav', dtype='float32')
    assert wav.ndim == 1 and rate == 16000
    audio = torch.from_numpy(wav).cuda()[None]
    frames = len(wav) * config.fps // rate
    identity = torch.zeros(1, 100, device='cuda')
    flame = inference.FLAME(inference.FLAMEConfig).cuda().eval()
    mus, meshes = {}, {}
    for p in PROPORTIONS:
        ref = reference(neutral, surprise, p)
        torch.manual_seed(42)
        sampled, mu, logvar = encoder(torch.from_numpy(ref).cuda()[None])
        assert all(t.shape == (1, config.d_style) and t.isfinite().all() for t in (sampled, mu, logvar))
        mus[p] = mu[0].cpu().numpy()
        torch.manual_seed(43)
        motion = inference.infer_coefficients(model, config, audio, identity, style_feat=sampled, cfg_cond=[])
        assert motion.shape == (1, frames, 106) and motion.isfinite().all()
        values = motion[0].cpu().numpy()
        np.save(out / 'generated_outputs' / f'surprise_{p:03d}.npy', values)
        meshes[p] = decode(flame, values * std + mean, identity)
        assert meshes[p].shape == (frames, 5023, 3)
        print(f'{p}% Surprise: {frames} frames', flush=True)

    embeddings, generation = [], []
    for p in PROPORTIONS:
        emb = dict(proportion=p, source_mode=mode)
        gen = dict(proportion=p, source_mode=mode, num_frames_generated=frames, style_seed=42, diffusion_seed=43)
        for baseline, label in ((0, 'neutral'), (100, 'surprise')):
            distance = np.linalg.norm(mus[p] - mus[baseline])
            mvd = 1000 * np.linalg.norm(meshes[p] - meshes[baseline], axis=-1).mean(dtype=np.float64)
            assert np.isfinite(distance) and np.isfinite(mvd)
            if p == baseline:
                assert distance == mvd == 0
            emb[f'd_emb_to_{label}'] = float(distance)
            gen[f'mvd_to_{label}_mm'] = mvd
        embeddings.append(emb)
        generation.append(gen)
    write_results(out, 'embedding', embeddings, ('d_emb_to_neutral', 'd_emb_to_surprise'), 'Embedding L2 distance')
    write_results(out, 'generation', generation, ('mvd_to_neutral_mm', 'mvd_to_surprise_mm'), 'Mean vertex displacement (mm)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neutral', type=Path)
    parser.add_argument('--surprise', type=Path)
    parser.add_argument('--input-space', choices=['raw', 'normalized'])
    parser.add_argument('--output', type=Path, help='New output directory')
    args = parser.parse_args()
    if any((args.neutral, args.surprise, args.input_space)):
        if not all((args.neutral, args.surprise, args.input_space)):
            parser.error('Official inputs require --neutral, --surprise and --input-space')
        paths, space, mode = (args.neutral, args.surprise), args.input_space, 'official'
    else:
        paths = [REFS / f'{name}_style_raw_1x106.npy' for name in ('neutral', 'surprise')]
        space, mode = 'raw', 'provisional_local'
    target = args.output or OUTPUT / mode
    if target.exists():
        parser.error(f'{target} exists. Select a new --output directory for a fresh run.')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / 'results'
        for folder in ('generated_outputs', 'csv', 'plots'):
            (out / folder).mkdir(parents=True)
        run(out, paths, space, mode)
        out.rename(target)


if __name__ == '__main__':
    main()

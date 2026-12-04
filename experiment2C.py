"""Measure the effect of reversing two 50-frame expression blocks."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from experiment2A import ROOT, REFS, HubertModel, inference, decode

from experiment2B import read_frame

OUTPUT = ROOT / 'experimental_data/task2/2C_mixed_styles'
PAIRS = (('A', 'AB'), ('B', 'AB'), ('A', 'BA'), ('B', 'BA'), ('AB', 'BA'))


def references(smile, surprise):
    a = np.repeat(smile, 50, axis=0)
    b = np.repeat(surprise, 50, axis=0)
    return {name: np.concatenate(halves) for name, halves in
            [('A', (a, a)), ('B', (b, b)), ('AB', (a, b)), ('BA', (b, a))]}


def write_results(out, name, rows, metric, ylabel):
    with (out / 'csv' / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    peak = max(row[metric] for row in rows) or 1
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="350" font-family="sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="20" y="26">{ylabel} | {rows[0]["source_mode"]}</text>',
             '<text x="20" y="52">A = Smile, B = Surprise (50 frames per mixed block)</text>']
    for tick in range(5):
        y = 285 - 46 * tick
        parts.append(f'<path d="M65 {y} H735" stroke="#ddd"/><text x="9" y="{y+4}">{peak*tick/4:.2f}</text>')
    for i, row in enumerate(rows):
        h = 184 * row[metric] / peak
        x = 130 + i*132
        color = '#ac451c' if row['comparison'] == 'AB vs BA' else '#286890'
        parts.append(f'<rect x="{x-32}" y="{285-h}" width="64" height="{h}" fill="{color}"/>')
        parts.append(f'<text x="{x}" y="{278-h}" text-anchor="middle">{row[metric]:.3f}</text>')
        parts.append(f'<text x="{x}" y="310" text-anchor="middle">{row["comparison"]}</text>')
    (out / 'plots' / f'{name}.svg').write_text('\n'.join(parts + ['</svg>']), encoding='utf-8')


@torch.inference_mode()
def run(out, paths, space, mode):
    with np.load(ROOT / 'coef_stats.npz') as stats:
        mean, std = [np.concatenate((stats['exp_'+k], stats['pose_'+k])) for k in ('mean','std')]
    smile, surprise = [read_frame(path, space, mean, std) for path in paths]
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
    for name, ref in references(smile, surprise).items():
        torch.manual_seed(42)
        sampled, mu, logvar = encoder(torch.from_numpy(ref).cuda()[None])
        assert all(t.shape == (1, config.d_style) and t.isfinite().all() for t in (sampled, mu, logvar))
        mus[name] = mu[0].cpu().numpy()
        torch.manual_seed(43)
        motion = inference.infer_coefficients(model, config, audio, identity, style_feat=sampled, cfg_cond=[])
        assert motion.shape == (1, frames, 106) and motion.isfinite().all()
        values = motion[0].cpu().numpy()
        np.save(out / 'generated_outputs' / f'{name}.npy', values)
        meshes[name] = decode(flame, values * std + mean, identity)
        assert meshes[name].shape == (frames, 5023, 3)
        print(f'{name}: {frames} frames', flush=True)

    embeddings, generation = [], []
    for left, right in PAIRS:
        comparison = f'{left} vs {right}'
        distance = float(np.linalg.norm(mus[left] - mus[right]))
        mvd = 1000 * np.linalg.norm(meshes[left] - meshes[right], axis=-1).mean(dtype=np.float64)
        if not np.isfinite([distance, mvd]).all() or min(distance, mvd) < 0:
            raise ValueError(f'Invalid distances for {comparison}')
        embeddings.append(dict(comparison=comparison, embedding_l2=distance, source_mode=mode))
        generation.append(dict(comparison=comparison, mvd_mm=mvd, num_frames_generated=frames,
                               source_mode=mode, style_seed=42, diffusion_seed=43))
    write_results(out, 'embedding', embeddings, 'embedding_l2', 'Embedding L2 distance')
    write_results(out, 'generation', generation, 'mvd_mm', 'Mean vertex displacement (mm)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smile', type=Path)
    parser.add_argument('--surprise', type=Path)
    parser.add_argument('--input-space', choices=['raw', 'normalized'])
    parser.add_argument('--output', type=Path, help='New output directory')
    args = parser.parse_args()
    if any((args.smile, args.surprise, args.input_space)):
        if not all((args.smile, args.surprise, args.input_space)):
            parser.error('Official inputs require --smile, --surprise and --input-space')
        paths, space, mode = (args.smile, args.surprise), args.input_space, 'official'
    else:
        paths = [REFS / f'{name}_style_raw_1x106.npy' for name in ('smile', 'surprise')]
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

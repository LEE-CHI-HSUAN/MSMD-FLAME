"""Compare five centered Angry blocks against pure Neutral and Angry."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from experiment2A import ROOT, REFS, HubertModel, inference, decode, load_inputs, subsample
from experiment2A import SEED_PAIRS, summarize_generation, plot_limits, error_bar, publish_results

PROPORTIONS = (0, 10, 50, 90, 100)
OUTPUT = ROOT / 'results/task_2B'


def reference(neutral, angry, proportion):
    neutral_frames = subsample(neutral, 100 - proportion)
    angry_frames = subsample(angry, proportion)
    middle = len(neutral_frames) // 2
    return np.concatenate((neutral_frames[:middle], angry_frames, neutral_frames[middle:]))


def write_results(out, name, rows, columns, ylabel, uncertainty=None):
    with (out / 'csv' / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    ymin, ymax = plot_limits(rows, columns, uncertainty)
    scale = 216 / (ymax - ymin)
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="810" height="370" font-family="sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="20" y="28">{ylabel} | {rows[0]["source_mode"]}</text>']
    for tick in range(5):
        y = 286 - 54 * tick
        parts.append(f'<path d="M72 {y} H660" stroke="#ddd"/><text x="8" y="{y+5}">{ymin+(ymax-ymin)*tick/4:.3f}</text>')
    for p in PROPORTIONS:
        parts.append(f'<text x="{80+5.7*p}" y="311" text-anchor="middle">{p}</text>')
    parts.append('<text x="282" y="345">Angry proportion (%)</text>')
    for i, (col, color, label) in enumerate(zip(columns, ('#2067a6', '#ad4919'), ('to Neutral', 'to Angry'))):
        points = []
        for row in rows:
            x = 80 + 5.7 * row['proportion']
            y = 286 - scale * (row[col] - ymin)
            if uncertainty:
                parts.append(error_bar(x, y, scale * row[uncertainty[col]], color))
            points.append(f'{x},{y}')
            parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        parts.append(f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-width="2" fill="none"/>')
        parts.append(f'<text x="683" y="{82+26*i}" fill="{color}">{label}</text>')
    (out / 'plots' / f'{name}.svg').write_text('\n'.join(parts + ['</svg>']), encoding='utf-8')


@torch.inference_mode()
def run(out, directory):
    mode = 'official'
    inputs, mean, std = load_inputs(directory, ('neutral', 'angry'))
    neutral, angry = inputs['neutral'], inputs['angry']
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
    embeddings, generation = [], []
    for trial, (style_seed, diffusion_seed) in enumerate(SEED_PAIRS):
        print(f"Seeds {style_seed}, {diffusion_seed}", flush=True)
        mus, meshes = {}, {}
        for p in PROPORTIONS:
            ref = reference(neutral, angry, p)
            torch.manual_seed(style_seed)
            sampled, mu, logvar = encoder(torch.from_numpy(ref).cuda()[None])
            assert all(t.shape == (1, config.d_style) and t.isfinite().all() for t in (sampled, mu, logvar))
            mus[p] = mu[0].cpu().numpy()
            torch.manual_seed(diffusion_seed)
            motion = inference.infer_coefficients(model, config, audio, identity, style_feat=sampled, cfg_cond=[])
            assert motion.shape == (1, frames, 106) and motion.isfinite().all()
            values = motion[0].cpu().numpy()
            if trial == 0:
                np.save(out / 'generated_outputs' / f'angry_{p:03d}.npy', values)
            meshes[p] = decode(flame, values * std + mean, identity)
            assert meshes[p].shape == (frames, 5023, 3)
            print(f'{p}% Angry: {frames} frames', flush=True)

        for p in PROPORTIONS:
            emb = dict(proportion=p, source_mode=mode)
            gen = dict(proportion=p, source_mode=mode, num_frames_generated=frames, style_seed=style_seed, diffusion_seed=diffusion_seed)
            for baseline, label in ((0, 'neutral'), (100, 'angry')):
                distance = np.linalg.norm(mus[p] - mus[baseline])
                mvd = 1000 * np.linalg.norm(meshes[p] - meshes[baseline], axis=-1).mean(dtype=np.float64)
                assert np.isfinite(distance) and np.isfinite(mvd)
                if p == baseline:
                    assert distance == mvd == 0
                emb[f'd_emb_to_{label}'] = float(distance)
                gen[f'mvd_to_{label}_mm'] = mvd
            if trial == 0:
                embeddings.append(emb)
            generation.append(gen)
    write_results(out, 'embedding', embeddings, ('d_emb_to_neutral', 'd_emb_to_angry'), 'Embedding L2 distance')
    metrics = ('mvd_to_neutral_mm', 'mvd_to_angry_mm')
    summary = summarize_generation(out, generation, metrics)
    uncertainty = {f'{metric}_mean': f'{metric}_std' for metric in metrics}
    write_results(out, 'generation', summary, tuple(uncertainty),
                  'Mean vertex displacement (mm), mean +/- 1 SD', uncertainty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references', type=Path, default=REFS)
    parser.add_argument('--output', type=Path, help='New output directory')
    args = parser.parse_args()
    target = args.output or OUTPUT
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / 'results'
        for folder in ('generated_outputs', 'csv', 'plots'):
            (out / folder).mkdir(parents=True)
        run(out, args.references)
        publish_results(out, target)


if __name__ == '__main__':
    main()

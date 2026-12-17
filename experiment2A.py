"""Compare 25- and 50-frame references with the same style at 100 frames."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.sax.saxutils import escape

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))

import inference
from msmd.models.hubert import HubertModel

SEED_PAIRS = [(42, 43), (100, 101), (200, 201), (300, 301), (400, 401)]
LENGTHS = (25, 50, 100)
REFS = ROOT / 'face'
OUTPUT = ROOT / 'results'
METHODS = ('spectre-norm-pad', 'spectre-pad-norm', 'tracker-100')
NAMES = {'neutral': 'thebear_neutral', 'happy': 'tga_happy', 'angry': 'andor_angry'}


@torch.inference_mode()
def decode(flame, coefficients, identity):
    """Decode all vertices with neutral global head pose and the sampled jaw."""
    physical = coefficients.astype(np.float32, copy=True)
    physical[:, 103:106] = 0
    expression = torch.as_tensor(physical[:, :100], device=identity.device)
    pose = torch.as_tensor(
        np.column_stack((physical[:, 103:106], physical[:, 100:103])),
        device=identity.device,
    )
    vertices = []
    for expr, pose_chunk in zip(expression.split(64), pose.split(64)):
        mesh, _, _ = flame(identity.expand(len(expr), -1), expr, pose_chunk,
                           return_lm2d=False, return_lm3d=False)
        vertices.append(mesh.cpu().numpy())
    result = np.concatenate(vertices)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite FLAME vertices')
    return result


def load_inputs(directory, styles):
    # Statistics are used only to denormalize generated motion for FLAME.
    with np.load(ROOT / 'coef_stats.npz') as stats:
        mean, std = [np.concatenate((stats['exp_' + key], stats['pose_' + key]))
                     for key in ('mean', 'std')]
    if (mean.shape != (106,) or std.shape != (106,) or not np.isfinite([mean, std]).all()
            or np.any(std < 0)):
        raise ValueError('Invalid coefficient statistics')
    references = {}
    for style in styles:
        name = NAMES[style]
        path = directory / f'{name}.npy'
        normalized = np.load(path, allow_pickle=False)
        if (normalized.ndim != 2 or normalized.shape[1] != 106 or len(normalized) < 100
                or normalized.dtype.kind != 'f'):
            raise ValueError(f'{path}: expected floating-point (T, 106) with T >= 100')
        normalized = normalized[:100].astype(np.float32, copy=False)
        if not np.isfinite(normalized).all() or np.all(normalized == normalized[0]):
            raise ValueError(f'{path}: expected finite, dynamic, normalized coefficients')
        references[style] = normalized
    return references, mean, std


def subsample(sequence, count):
    if count == 0:
        return sequence[:0]
    indices = np.arange(count, dtype=np.int64) * len(sequence) // count
    return sequence[indices]


def summarize_generation(out, raw_rows, metrics):
    with (out / 'csv' / 'generation_raw.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_rows[0])
        writer.writeheader()
        writer.writerows(raw_rows)
    # Runs append identical condition order for each seed pair.
    stride = len(raw_rows) // len(SEED_PAIRS)
    summary = []
    for index, first in enumerate(raw_rows[:stride]):
        row = {key: value for key, value in first.items()
               if key not in (*metrics, 'style_seed', 'diffusion_seed')}
        for metric in metrics:
            values = np.array([trial[metric] for trial in raw_rows[index::stride]], dtype=np.float64)
            row[f'{metric}_mean'] = float(values.mean())
            row[f'{metric}_std'] = float(values.std(ddof=1))
        summary.append(row)
    return summary


def plot_limits(rows, metrics, uncertainty):
    lows = [row[key] - (row[uncertainty[key]] if uncertainty else 0)
            for row in rows for key in metrics]
    highs = [row[key] + (row[uncertainty[key]] if uncertainty else 0)
             for row in rows for key in metrics]
    return min(0, *lows), max(0, *highs) or 1


def error_bar(x, y, spread, color):
    return (f'<path d="M{x} {y-spread} V{y+spread} M{x-4} {y-spread} h8 '
            f'M{x-4} {y+spread} h8" stroke="{color}" fill="none"/>')


def publish_results(staged, target):
    # Only replace files produced by this run, preserving other local artifacts.
    target.mkdir(parents=True, exist_ok=True)
    for folder in staged.iterdir():
        destination = target / folder.name
        destination.mkdir(exist_ok=True)
        for file in folder.iterdir():
            file.replace(destination / file.name)


def export(out, name, rows, metric, axis, uncertainty=None):
    with (out / 'csv' / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    styles = list(dict.fromkeys(row['style_name'] for row in rows))
    ymin, ymax = plot_limits(rows, (metric,), uncertainty)
    scale = 220 / (ymax - ymin)
    height = max(380, 90 + 24 * len(styles))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" font-family="sans-serif"><rect width="100%" height="100%" fill="white"/>',
           f'<text x="20" y="28">{axis} | {rows[0]["source_mode"]}</text>']
    for tick in range(5):
        y = 285 - tick * 55
        svg.append(f'<path d="M75 {y} H680" stroke="#ddd"/><text x="8" y="{y+5}">{ymin+(ymax-ymin)*tick/4:.3f}</text>')
    def xpos(length):
        return 90 + (length - 25) * 7.6
    for length in LENGTHS:
        svg.append(f'<text x="{xpos(length)}" y="311" text-anchor="middle">{length}</text>')
    svg.append('<text x="287" y="345">Reference length (frames)</text>')
    for i, style in enumerate(styles):
        color = f'hsl({i*137%360},65%,39%)'
        points = []
        for row in rows:
            if row['style_name'] == style:
                x, y = xpos(row['length']), 285 - scale * (row[metric] - ymin)
                if uncertainty:
                    svg.append(error_bar(x, y, scale * row[uncertainty[metric]], color))
                points.append(f'{x},{y}')
                svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        svg.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none"/>')
        svg.append(f'<text x="702" y="{70+24*i}" fill="{color}">{escape(style)}</text>')
    (out / 'plots' / f'{name}.svg').write_text('\n'.join(svg + ['</svg>']), encoding='utf-8')


@torch.inference_mode()
def run(out, directory):
    references, mean, std = load_inputs(directory, NAMES)
    sources = {style: {length: subsample(sequence, length) for length in LENGTHS}
               for style, sequence in references.items()}
    cache = ROOT / '.cache/huggingface/hub/models--facebook--hubert-base-ls960'
    snapshot = cache / 'snapshots' / (cache / 'refs/main').read_text().strip()
    loader = HubertModel.from_pretrained
    with patch.object(HubertModel, 'from_pretrained', side_effect=lambda _, **kw: loader(str(snapshot), **kw)):
        model, encoder, config = inference.load_model_and_style_encoder(ROOT / 'pretrained_models/checkpoints/MSMD', '0180000', 'cuda')
    assert config.style_enc_model_style == 'vae2' and config.n_motions == 100 and config.fps == 25
    wav, rate = sf.read(ROOT / 'data/baseline/FAST.wav', dtype='float32')
    assert wav.ndim == 1 and rate == 16000
    audio = torch.from_numpy(wav).cuda()[None]
    identity = torch.zeros(1, 100, device='cuda')
    flame = inference.FLAME(inference.FLAMEConfig).cuda().eval()
    embed_rows, motion_rows = [], []
    for trial, (style_seed, diffusion_seed) in enumerate(SEED_PAIRS):
        print(f"Seeds {style_seed}, {diffusion_seed}", flush=True)
        for style, refs in sources.items():
            mus, meshes = {}, {}
            for length, ref in refs.items():
                key = f'{style}_L{length}'
                torch.manual_seed(style_seed)
                sampled, mu, logvar = encoder(torch.from_numpy(ref).cuda()[None])
                for tensor in (sampled, mu, logvar):
                    assert tensor.shape == (1, config.d_style) and tensor.isfinite().all()
                mus[length] = mu[0].cpu().numpy()
                torch.manual_seed(diffusion_seed)
                motion = inference.infer_coefficients(model, config, audio, identity, style_feat=sampled, cfg_cond=[])
                assert motion.shape == (1, len(wav)*25//rate, 106) and motion.isfinite().all()
                values = motion[0].cpu().numpy()
                if trial == 0:
                    np.save(out / 'generated_outputs' / key, values)
                meshes[length] = decode(flame, values * std + mean, identity)
                assert meshes[length].shape == (len(values), 5023, 3)
                print(f'{style} L={length}: {len(values)} frames', flush=True)
            for length in LENGTHS:
                common = dict(source_mode='official_dynamic', style_name=style,
                              length=length, baseline_length=100)
                distance = float(np.linalg.norm(mus[length] - mus[100]))
                mvd = np.linalg.norm(meshes[length]-meshes[100], axis=-1).mean(dtype=np.float64)*1000
                if not np.isfinite([distance, mvd]).all() or (length == 100 and (distance != 0 or mvd != 0)):
                    raise ValueError(f'{style} L={length}: invalid distance to baseline')
                if trial == 0:
                    embed_rows.append(dict(common, embedding_dim=config.d_style, distance_to_len100=distance))
                motion_rows.append(dict(common, num_frames_generated=len(meshes[length]), mvd_to_len100_mm=mvd,
                                        audio_name='FAST.wav', identity_name='zero shape', style_seed=style_seed, diffusion_seed=diffusion_seed))
    export(out, 'embedding', embed_rows, 'distance_to_len100', 'Embedding distance to L=100')
    summary = summarize_generation(out, motion_rows, ('mvd_to_len100_mm',))
    export(out, 'generation', summary, 'mvd_to_len100_mm_mean',
           'Mean vertex displacement to L=100 (mm), mean +/- 1 SD',
           {'mvd_to_len100_mm_mean': 'mvd_to_len100_mm_std'})


def run_methods(task, runner):
    parser = argparse.ArgumentParser(description=f'Run {task} with normalized style references')
    parser.add_argument('--references', type=Path, default=REFS,
                        help='Root containing normalized face_<method> directories')
    parser.add_argument('--output', type=Path, default=OUTPUT, help='Results root')
    parser.add_argument('--method', choices=METHODS, help='Run only this reference pipeline')
    args = parser.parse_args()
    methods = (args.method,) if args.method else METHODS
    for method in methods:
        reference_dir = args.references / f'face_{method}'
        target = args.output / f'results_{method}' / task
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f'{task}: {method}', flush=True)
        with TemporaryDirectory(dir=target.parent, prefix='.task2-') as tmp:
            out = Path(tmp)
            for folder in ('generated_outputs', 'csv', 'plots'):
                (out / folder).mkdir()
            runner(out, reference_dir)
            publish_results(out, target)
        print(target)


if __name__ == '__main__':
    run_methods('task_2A', run)

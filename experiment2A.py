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

LENGTHS = (25, 50, 100)
OUTPUT = ROOT / 'experimental_data/task2/2A_reference_length'
REFS = ROOT / 'experimental_data/task2/references'
NAMES = ('neutral', 'smile', 'surprise')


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


def build(path, local, space, frame, mean, std):
    x = np.load(path, allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 106 or x.dtype.kind != 'f' or not np.isfinite(x).all():
        raise ValueError(f'{path}: expected finite floating-point (T, 106)')
    if local and len(x) != 1:
        raise ValueError(f'{path}: expected one raw frame')
    if not local and len(x) < 100:
        print(f'Skipping {path.name}: only {len(x)} frames', flush=True)
        return None
    if frame is not None and not 0 <= frame < len(x):
        raise ValueError(f'{path}: frame {frame} outside sequence')
    if space == 'raw':
        x = (x - mean) / (std + 1e-9)
    x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f'{path}: conversion produced nonfinite coefficients')
    if local or frame is not None:
        selected = 0 if local else frame
        x = np.repeat(x[selected:selected + 1], 100, axis=0)
    return {length: x[:length] for length in LENGTHS}


def export(out, name, rows, metric, axis):
    with (out / 'csv' / f'{name}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    styles = list(dict.fromkeys(row['style_name'] for row in rows))
    ymax = max(row[metric] for row in rows) or 1
    height = max(380, 90 + 24 * len(styles))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" font-family="sans-serif"><rect width="100%" height="100%" fill="white"/>',
           f'<text x="20" y="28">{axis} | {rows[0]["source_mode"]}</text>']
    for tick in range(5):
        y = 285 - tick * 55
        svg.append(f'<path d="M75 {y} H680" stroke="#ddd"/><text x="8" y="{y+5}">{ymax*tick/4:.3f}</text>')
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
                x, y = xpos(row['length']), 285 - 220 * row[metric] / ymax
                points.append(f'{x},{y}')
                svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        svg.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none"/>')
        svg.append(f'<text x="702" y="{70+24*i}" fill="{color}">{escape(style)}</text>')
    (out / 'plots' / f'{name}.svg').write_text('\n'.join(svg + ['</svg>']), encoding='utf-8')


@torch.inference_mode()
def run(args, sources, out, mean, std):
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
    for style, refs in sources.items():
        mus, meshes = {}, {}
        for length, ref in refs.items():
            key = f'{style}_L{length}'
            torch.manual_seed(42)
            sampled, mu, logvar = encoder(torch.from_numpy(ref).cuda()[None])
            for tensor in (sampled, mu, logvar):
                assert tensor.shape == (1, config.d_style) and tensor.isfinite().all()
            mus[length] = mu[0].cpu().numpy()
            torch.manual_seed(43)
            motion = inference.infer_coefficients(model, config, audio, identity, style_feat=sampled, cfg_cond=[])
            assert motion.shape == (1, len(wav)*25//rate, 106) and motion.isfinite().all()
            values = motion[0].cpu().numpy()
            np.save(out / 'generated_outputs' / key, values)
            meshes[length] = decode(flame, values * std + mean, identity)
            assert meshes[length].shape == (len(values), 5023, 3)
            print(f'{style} L={length}: {len(values)} frames', flush=True)
        for length in LENGTHS:
            common = dict(source_mode=args.mode, style_name=style, length=length, baseline_length=100,
                          input_space=args.input_space, repeated_frame=args.frame if args.mode == 'official_sequence' else 0)
            embed_rows.append(dict(common, embedding_dim=config.d_style,
                                   distance_to_len100=float(np.linalg.norm(mus[length]-mus[100]))))
            mvd = np.linalg.norm(meshes[length]-meshes[100], axis=-1).mean(dtype=np.float64)*1000
            motion_rows.append(dict(common, num_frames_generated=len(meshes[length]), mvd_to_len100_mm=mvd,
                                    audio_name='FAST.wav', identity_name='zero shape', style_seed=42, diffusion_seed=43))
    export(out, 'embedding', embed_rows, 'distance_to_len100', 'Embedding distance to L=100')
    export(out, 'generation', motion_rows, 'mvd_to_len100_mm', 'Mean vertex displacement to L=100 (mm)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['local_raw','official_sequence'], default='local_raw')
    parser.add_argument('--references', type=Path)
    parser.add_argument('--input-space', choices=['raw','normalized'])
    parser.add_argument('--frame', type=int, help='Repeat this zero-based official frame instead of taking prefixes')
    parser.add_argument('--output', type=Path, help='New result directory')
    args = parser.parse_args()
    local = args.mode == 'local_raw'
    if local:
        if args.frame is not None or args.input_space == 'normalized':
            parser.error('Local mode requires raw, single-frame inputs')
        args.input_space = 'raw'
        files = {s: (args.references or REFS) / f'{s}_style_raw_1x106.npy' for s in NAMES}
        name = 'provisional_local'
    else:
        if args.references is None or args.input_space is None:
            parser.error('Official mode requires --references and --input-space')
        files = {p.stem: p for p in sorted(args.references.glob('*.npy'))}
        name = 'official_dynamic' if args.frame is None else f'official_repeated_frame_{args.frame}'
    target = args.output or OUTPUT / name
    if target.exists():
        parser.error(f'{target} already exists; use --output for a new run')
    with np.load(ROOT / 'coef_stats.npz') as stats:
        mean, std = [np.concatenate((stats['exp_'+k], stats['pose_'+k])) for k in ('mean','std')]
    sources = {}
    for style, path in files.items():
        refs = build(path, local, args.input_space, args.frame, mean, std)
        if refs is not None:
            sources[style] = refs
    if not sources:
        parser.error('No eligible references')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / 'results'
        for sub in ('generated_outputs','csv','plots'):
            (out / sub).mkdir(parents=True)
        run(args, sources, out, mean, std)
        out.rename(target)
    print(target)


if __name__ == '__main__':
    main()

"""All-step explicit-basis sensitivity experiment. Run from the repository root."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.sax.saxutils import escape

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'experimental_data/task1'
ARCHIVE = DATA / 'references'
DYNAMIC = DATA / 'dynamic_references'
MODEL = ROOT / 'pretrained_models/checkpoints/MSMD'
ITERATION = '0180000'
AUDIO = ROOT / 'data/baseline/FAST.wav'
STATS = ROOT / 'coef_stats.npz'
SCALES = (0, 1, 2)
PAIRS = ((0, 1), (1, 2), (0, 2))
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))

from inference import (FLAME, FLAMEConfig, infer_coefficients, infer_style_code,
                       load_basis_reference, load_model_and_style_encoder)
from render_components import decode, render_comparison


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def discover(directory, provisional, *, pilot=False, reference_id=None):
    if provisional:
        if list(directory.glob('*.npy')):
            raise ValueError('Dynamic references are present. Use the formal pilot/run commands.')
        manifest = json.loads((ARCHIVE / 'manifest.json').read_text())['sha256']
        paths = [ARCHIVE / f'style_{i}.npy' for i in range(11)]
        if set(manifest) != {p.name for p in paths} or any(sha(p) != manifest[p.name] for p in paths):
            raise ValueError('Static archive integrity check failed')
    else:
        if directory.resolve().is_relative_to(ARCHIVE.resolve()):
            raise ValueError('The static archive cannot be a formal input.')
        paths = sorted(directory.glob('*.npy'), key=lambda p: p.name.casefold())
        if not paths:
            raise SystemExit(f'Formal experiment pending: no dynamic .npy files in {directory}')
        if pilot:
            paths = [p for p in paths if p.stem == reference_id] if reference_id else paths[:1]
            if not paths:
                raise ValueError(f'Unknown pilot reference ID: {reference_id}')
    for path in paths:
        x = load_basis_reference(path, 106, 100)
        if not provisional and np.all(x == x[0]):
            raise ValueError(f'{path}: static sequence in the dynamic input directory')
    return paths


def read_conditions(out, path, settings):
    bundle = out / path.stem
    motions = []
    for scale in SCALES:
        folder = bundle / f'scale_{scale}'
        meta = json.loads((folder / 'metadata.json').read_text())
        expected = dict(settings, reference_id=path.stem, source=str(path.resolve()),
                        reference_sha256=sha(path), style_basis_scale=scale,
                        reverse_updates=math.ceil(settings['frames'] / settings['window_frames'])
                                        * settings['diffusion_steps'])
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Incompatible cached settings in {folder}')
        motion_file = folder / 'motion.npy'
        motion = np.load(motion_file, allow_pickle=False)
        if (motion.shape != (settings['frames'], 106) or not np.isfinite(motion).all()
                or sha(motion_file) != meta['motion_sha256']):
            raise ValueError(f'Invalid motion file: {motion_file}')
        motions.append(motion)
    return motions


@torch.inference_mode()
def generate(paths, out, settings):
    pending = []
    for path in paths:
        if (out / path.stem).exists():
            read_conditions(out, path, settings)
            print(f'{path.stem}: verified saved conditions', flush=True)
        else:
            pending.append(path)
    if not pending:
        return
    from huggingface_hub import try_to_load_from_cache
    cached_weights = try_to_load_from_cache('facebook/hubert-base-ls960', 'pytorch_model.bin')
    if not isinstance(cached_weights, str):
        raise FileNotFoundError('Expected the pretrained HuBERT weights in the local Hugging Face cache')
    model, encoder, args = load_model_and_style_encoder(
        MODEL, ITERATION, 'cuda', hubert_model_dir=Path(cached_weights).parent)
    if (type(model).__name__, model.target, model.motion_feat_dim, args.n_motions, args.fps) != (
            'DiffTalkingHead_static_dynamic_celebv_text_k_basis', 'sample', 106, 100, 25):
        raise ValueError('Unexpected checkpoint configuration')
    audio = torch.from_numpy(sf.read(AUDIO, dtype='float32')[0]).cuda()[None]
    shape = torch.zeros(1, 100, device='cuda')
    for path in pending:
        bundle = out / path.stem
        reference = torch.from_numpy(load_basis_reference(path, model.motion_feat_dim, args.n_motions)).cuda()[None]
        torch.manual_seed(settings['style_seed'])
        style = infer_style_code(encoder, reference, args)
        def sample(scale):
            torch.manual_seed(settings['diffusion_seed'])
            return infer_coefficients(model, args, audio, shape, style_feat=style, cfg_cond=[],
                                      cfg_scale=1.0, style_basis_scale=scale)

        ordinary = sample(None)
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        expected_steps = math.ceil(settings['frames']/args.n_motions) * model.diffusion_sched.num_steps
        with TemporaryDirectory(dir=out) as tmp:
            staged = Path(tmp) / 'conditions'
            for scale in SCALES:
                count = 0
                original_scale = model._scale_explicit_basis
                def checked_scale(basis, requested):
                    nonlocal count
                    if requested != scale:
                        raise ValueError('Inconsistent reverse-step scale')
                    count += 1
                    return original_scale(basis, requested)

                with patch.object(model, '_scale_explicit_basis', new=checked_scale):
                    motion = sample(scale)
                if count != expected_steps or motion.shape != (1, settings['frames'], 106) or not motion.isfinite().all():
                    raise ValueError('Invalid reverse-step count or final motion')
                if not (torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(gpu_rng, torch.cuda.get_rng_state())):
                    raise ValueError('Paired sampling consumed different randomness')
                if scale == 1:
                    torch.testing.assert_close(motion, ordinary, atol=0, rtol=0)
                folder = staged / f'scale_{scale}'
                folder.mkdir(parents=True)
                target = folder / 'motion.npy'
                np.save(target, motion[0].cpu().numpy())
                meta = dict(settings, reference_id=path.stem, source=str(path.resolve()),
                            reference_sha256=sha(path), reference_frames=reference.shape[1],
                            style_basis_scale=scale, reverse_updates=count, motion_sha256=sha(target))
                (folder / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
                print(f'{path.stem}: scale {scale}, {count} updates', flush=True)
            staged.rename(bundle)


def mesh_bundle(flame, shape, stats, motions):
    mean, std = stats
    meshes = []
    for motion in motions:
        physical = motion * std + mean
        physical[:, 103:106] = 0
        meshes.append(decode(flame, physical, shape))
    return meshes


def displacement(a, b):
    # FLAME native geometry is in meters. Average the Euclidean norm,
    # not the norm of the average vector.
    return 1000 * np.linalg.norm(a - b, axis=-1).mean(dtype=np.float64)


def plot(rows, target, label):
    colors = ('#2874a6', '#d07824', '#548354')
    keys = ('D01_mm','D12_mm','D02_mm')
    width = max(720, 70 * len(rows) + 100)
    base, height = 300, 205
    top = max(row[k] for row in rows for k in keys) or 1
    stride = (width-100) / len(rows)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="410" font-family="sans-serif"><rect width="100%" height="100%" fill="white"/>',
             f'<text x="20" y="26">{label} | Mean vertex displacement (mm)</text>']
    for j,k in enumerate(keys):
        parts.append(f'<text x="{30+j*110}" y="58" fill="{colors[j]}">{k[:3]}</text>')
    for j in range(5):
        y = base-height*j/4
        parts.append(f'<path d="M 63 {y} H {width-15}" stroke="#ddd"/><text x="5" y="{y+4}" font-size="12">{top*j/4:.3f}</text>')
    for i,row in enumerate(rows):
        x = 72+i*stride
        for j,k in enumerate(keys):
            h = height*row[k]/top
            parts.append(f'<rect x="{x+j*stride*.24}" y="{base-h}" width="{stride*.22}" height="{h}" fill="{colors[j]}"><title>{row[k]:.6f} mm</title></rect>')
        parts.append(f'<text transform="translate({x},{base+15}) rotate(30)" font-size="12">{escape(row["reference_id"])}</text>')
    target.write_text('\n'.join(parts+['</svg>']),encoding='utf-8')


@torch.inference_mode()
def analyze(paths, out, settings, render):
    flame = FLAME(FLAMEConfig).cuda().eval()
    identity = torch.zeros(1,100,device='cuda')
    template = flame.v_template
    if template.shape != (5023,3):
        raise ValueError('Unexpected FLAME mesh')
    with np.load(STATS) as s:
        stats = tuple(np.concatenate((s['exp_'+k], s['pose_'+k])) for k in ('mean','std'))
    rows = []
    for path in paths:
        meshes = mesh_bundle(flame, identity, stats, read_conditions(out, path, settings))
        if any(v.shape != (settings['frames'], len(template), 3) for v in meshes):
            raise ValueError('Unexpected decoded shape')
        ds = [displacement(meshes[a], meshes[b]) for a,b in PAIRS]
        if not np.isfinite(ds).all() or 2*max(ds) > sum(ds)+1e-6:
            raise ValueError(f'MVD validation failed for {path.name}')
        rows.append(dict(reference_id=path.stem,style_seed=settings['style_seed'],
                         diffusion_seed=settings['diffusion_seed'],frames=settings['frames'],
                         D01_mm=ds[0],D12_mm=ds[1],D02_mm=ds[2]))
    with (out/'mvd.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows,out/'mvd.svg',settings['population'])
    winner = max(rows,key=lambda row: row['D01_mm'])
    print('Largest removal effect:',winner,flush=True)
    if render:
        ref = next(p for p in paths if p.stem == winner['reference_id'])
        meshes = mesh_bundle(flame,identity,stats,read_conditions(out,ref,settings))
        render_comparison(meshes,flame.faces_tensor.cpu().numpy(),AUDIO,settings['fps'],
                          out/'comparisons'/f'{ref.stem}.mp4')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['pilot','run','analyze','render','provisional'])
    ap.add_argument('--references',type=Path,default=DYNAMIC)
    ap.add_argument('--reference-id',help='Pilot only. Default: first filename in stable order.')
    args = ap.parse_args()
    provisional = args.command == 'provisional'
    if args.reference_id and args.command != 'pilot':
        ap.error('--reference-id only applies to pilot')
    paths = discover(args.references, provisional, pilot=args.command == 'pilot',
                     reference_id=args.reference_id)
    out = DATA / ('provisional_static_results' if provisional else 'dynamic_results')
    out.mkdir(parents=True,exist_ok=True)
    info = sf.info(AUDIO)
    if info.samplerate != 16000 or info.channels != 1:
        raise ValueError('Expected a 16 kHz mono WAV')
    ckpt = MODEL/'checkpoints'/f'iter_{ITERATION}.pt'
    settings = dict(population='PROVISIONAL static' if provisional else 'Formal dynamic',
                    style_seed=42,diffusion_seed=43,fps=25,frames=info.frames*25//16000,
                    audio=str(AUDIO),audio_sha256=sha(AUDIO),audio_samples=info.frames,
                    checkpoint=str(ckpt),checkpoint_sha256=sha(ckpt),config_sha256=sha(MODEL/'args.json'),
                    stats_sha256=sha(STATS),shape_reference='all_zero',cfg_cond=[],dynamic_threshold=None,
                    window_frames=100, diffusion_steps=500, target='sample', device='cuda')
    if provisional:
        print('Formal dynamic experiment pending. Running static numerical test only.',flush=True)
    if args.command in ('provisional','pilot','run'):
        generate(paths,out,settings)
    if args.command == 'pilot':
        read_conditions(out,paths[0],settings)
    else:
        analyze(paths,out,settings,args.command=='render')


if __name__=='__main__':
    main()

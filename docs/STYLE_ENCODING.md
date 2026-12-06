# Video reference style encoding

This pipeline joins video reconstruction to the **existing** MSMD style encoder. The checkpoint, not a generic face embedding model, defines the style feature. Reconstruction is an experimental input adapter; its coefficient distribution has not been compared with the checkpoint's training LMDB.

## Checkpoint contract

The downloaded CelebV-Text checkpoint (`iter_0180000.pt`) declares `vae2`, 106 motion channels, 25 fps, 100 reference motions, and a 256D style vector. The 106 input channels are ordered as FLAME expression `[100]`, jaw axis-angle `[3]`, and head rotation `[3]`. Identity shape is not part of this style input. The dataset loader normalizes expression and the six pose channels separately with `(x - mean) / (std + 1e-9)`.

The checkpoint's `args.json` points at statistics inside the author's processed LMDB. If that path is unavailable, the tools use the author-repository `coef_stats.npz` and record its hash and source. Its dimensions fit, but equality to that LMDB copy is unverified. For controlled experiments, pass the exact training `coef_stats.npz` with `--stats`.

The VAE2 encoder applies input convolutions, positional encoding, a transformer, output convolutions, temporal mean pooling, then splits the pooled vector into `mu` and `logvar`. Its forward pass samples even in eval mode. `--style_mode mean` returns `mu`; `sample` uses the sampled vector and a seed. Intermediate features are captured from the output convolution just before pooling. The default reference length is 100 frames. The current positional encoding implementation permits at most 599 frames; `--max_frames 0` uses that limit and does not pad.

## Reconstruction path and limits

The [DiffPoseTalk preprocessing guide](https://github.com/DiffPoseTalk/DiffPoseTalk/tree/main/scripts_for_dataset) uses SPECTRE expression/jaw, MICA identity shape, and 6DRepNet head pose. Its formatting scripts constrain jaw rotation and smooth expression, jaw, and head pose. SPECTRE's released configuration emits 50 expression channels, while this checkpoint requires 100. The video tool therefore uses FLAME Head Tracker's 100D FLAME landmark fitting, initialized by DECA, and uses 6DRepNet for head rotation. It applies the DiffPoseTalk pose conversion/smoothing steps. MICA is not loaded: shape is excluded from MSMD's 106D style input. DECA's 100D shape initializes the tracker's 300D identity vector by zero-padding. This substitute can affect fitted expression, so the output remains experimental until compared with paired training data.

The FLAME Head Tracker and 6DRepNet need their own Python environment. The repo's main `uv sync` environment remains for MSMD inference. On Linux, create the optional environment with uv, then follow the tracker's instructions for PyTorch3D and its assets:

```bash
git clone https://github.com/PeizhiYan/flame-head-tracker.git
uv venv .venv-style-recon --python 3.10
uv pip install --python .venv-style-recon/bin/python --torch-backend auto torch torchvision
uv pip install --python .venv-style-recon/bin/python \
  -r flame-head-tracker/requirements.txt
uv pip install --python .venv-style-recon/bin/python sixdrepnet==0.1.6
```

PyTorch3D must build against the selected PyTorch/CUDA toolchain; use a compatible CUDA compiler as described in the tracker's README. Check the environment with `.venv-style-recon/bin/python -c "import torch; print(torch.cuda.is_available())"`. The successful A100 run here used Python 3.10.12, PyTorch 2.11.0, torchvision 0.26.0, PyTorch3D 0.7.8, MediaPipe 0.10.15, and 6DRepNet 0.1.6. These are the tested versions, not a CUDA requirement; choose a PyTorch build compatible with the machine's driver and a matching PyTorch3D build.

The code expects these tracker assets in its checkout:

The successful A100 run here used Python 3.10.12, PyTorch 2.11.0, torchvision 0.26.0, PyTorch3D 0.7.8, MediaPipe 0.10.15, and 6DRepNet 0.1.6. These are the tested versions, not a CUDA requirement; choose a PyTorch build compatible with the machine's driver and a matching PyTorch3D build.

- `models/deca_model.tar`
- `models/face_landmarker.task`
- `models/79999_iter.pth`
- `models/head_template.obj` and the accompanying DECA texture/render assets
- `models/FLAME2020/generic_model.pkl` and `models/landmark_embedding.npy`

For the MSMD-facing FLAME assets, this repo uses `pretrained_models/flame/generic_model.pkl`, `landmark_embedding.npy`, and `FLAME_albedo_from_BFM.npz`. Do not copy licensed model weights or FLAME assets into Git. DECA is run only after the user accepts the [DECA MPG license](https://github.com/yfeng95/DECA/blob/master/LICENSE). The pipeline does not load MICA or its checkpoint.

## Run video to style feature

First verify the two environments can see the GPU and that the main checkpoint is downloaded:

```bash
source .venv/bin/activate
export HF_HOME="$PWD/pretrained_models/huggingface"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

Then run the pipeline. Point `--reconstruction_python` at the Python executable for the separate FLAME Head Tracker/6DRepNet environment:

```bash
python tools/video_to_style.py \
  --video reference.mp4 \
  --tracker_root /path/to/flame-head-tracker \
  --reconstruction_python /path/to/tracker-env/bin/python \
  --model_dir pretrained_models/checkpoints/downloaded/celeb_v_text_dataset \
  --output_dir outputs/reference \
  --device cuda:0 \
  --style_mode mean \
  --deca_license_accepted
```

Omit `--style_mode mean` for sampled encoding; `--seed` defaults to 42. Use `--stats /path/to/training/coef_stats.npz` to override the fallback statistics. The pipeline rejects an existing nonempty output directory. It saves `raw_flame_params.npz`, raw and normalized motion, `style_feature.npy`, `style_mu.npy`, `style_logvar.npy`, `intermediate_features.npy`, and `metadata.json`. `_work/` retains frame-level tracker results, representative tracker preview images, 6DRepNet rotations, and stage metadata.

Input resolution, detector misses, frame interpolation, fps, pose processing, normalization statistics, encoder/checkpoint hashes, truncation, random seed, and the reconstruction compatibility caveat are recorded in metadata. Missing endpoints, long gaps, invalid rotations, or nonfinite values fail with an error. `--max_gap N` allows interpolation of bounded interior gaps; the default is to reject all gaps.

## Existing motion input

To avoid reconstruction during experiments, encode a `[T,106]` motion array directly. `motion_kind` must explicitly identify raw or normalized coefficients. Raw input also requires a description of the pose convention and training statistics:

```bash
python tools/encode_style.py \
  --motion reference_motion.npy --motion_kind raw --input_fps 25 \
  --pose_convention 'FLAME jaw/head axis-angle in radians; document coordinate frame' \
  --stats /path/to/training/coef_stats.npz \
  --model_dir pretrained_models/checkpoints/downloaded/celeb_v_text_dataset \
  --output_dir outputs/reference-motion --style_mode mean --save_intermediate --device cuda
```

For already normalized, checkpoint-compatible `[T,106]` motion, use `--motion_kind normalized` and omit `--stats`. Never pass normalized motion as raw; the CLI will normalize it again. Resampling uses the training loader's endpoint-aligned linear interpolation. The tools do not pad sequences.

## Use the saved style in diffusion inference

```bash
python inference.py \
  --model_dir pretrained_models/checkpoints/downloaded/celeb_v_text_dataset \
  --audio driving.wav \
  --style_feature outputs/reference/style_feature.npy \
  --output generated_motion.npy --device cuda:0 --seed 42
```

`--style_feature` and the original `--style_coef` input are mutually exclusive; the old workflow remains supported. Generated motion is checkpoint output (for this checkpoint, 106 channels). `--shape_coef` still controls the generated character identity independently from reference style.

## Validation status

With the downloaded checkpoint and the two local RAVDESS references, the complete video-to-feature pipeline ran on GPU: neutral fitted 98/98 frames and encoded 82 motion frames; happy fitted 103/103 and encoded 86. 6DRepNet returned finite rotations for every frame. Both produced finite 256D mean features and `[T,512]` intermediate features. The checkpoint compatibility test matched the new encoder wrapper to the original `infer_style_code()` exactly for the same synthetic motion and RNG state. The actual style-feature inference path and the legacy `--style_coef` path each generated 82 finite 106D frames from the same audio and seed.

As a diagnostic, the neutral and happy mean embeddings had Euclidean distance 3.54 and cosine similarity 0.960. Holding audio and diffusion seed fixed, the generated motions differed with RMS 0.718 (expression 0.731, jaw 0.436, head 0.430). These results show that the current pipeline changes the encoder input and generated sequence; they do not prove semantic style transfer.

There is concrete evidence of a representation mismatch: with the repository `coef_stats.npz` fallback, normalized expression values ranged from about -50.8 to 60.5 for neutral and -69.5 to 67.6 for happy; 1,841/8,200 neutral values and 2,155/8,600 happy values had magnitude above 10 normalized units. The exact checkpoint-configured LMDB statistics and paired training motions are unavailable, so these values cannot be attributed conclusively to the reconstruction backend versus the fallback statistics. Treat the saved features as experimental, not verified training-distribution-compatible MSMD styles. P0 acceptance remains open until the exact training statistics and a training-compatible reconstruction representation are compared. Do not present the generation metric above as proof of style fidelity.

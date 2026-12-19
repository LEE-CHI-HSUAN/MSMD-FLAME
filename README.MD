# MSMD: Motion Style and Motion Diffusion

Semi-Official code release for the MSMD paper based on FLAME coefficients rather than the original SEREP model for reproducibility. This code is produced by *Yifang (Evan) Pan*, after the internship with Ubisoft La Forge has terminated, and not trained on any internal data and pretrained model from Ubisoft La Forge.

MSMD is a speech-driven 3D facial animation system that generates stylistic, diverse FLAME motion coefficients from audio, and a 4-second (100 frames @ 25-fps) style reference. 

---

## Repository Structure

```
MSMD/
├── msmd/                    # Main package
│   ├── models/              # DiffTalkingHead, StyleEncoder, FLAME
│   ├── data/                # Dataset loaders and factory
│   ├── utils/               # Loss functions, utilities
│   └── options/             # Argument parsers
├── train_diffusion.py       # Train the denoising network (MSMD / DPT)
├── train_se.py              # Train the style encoder
├── inference.py             # Standalone inference script
├── scripts/
│   ├── train_msmd.sh        # Training script for MSMD model
│   ├── train_dpt.sh         # Training script for DiffPoseTalk baseline
│   └── train_se.sh          # Training script for style encoder
├── data/                    # Put your datasets here
└── pretrained_models/
    └── flame/               # FLAME model files (see below)
```

---

## Installation

With [uv](https://docs.astral.sh/uv/), create the environment from the lockfile:

```bash
uv sync
source .venv/bin/activate
```

The locked environment includes Chumpy for loading FLAME model files and Ruff
for development. To install the dataset download tools as well, run
`uv sync --group downloads`. This group adds `gdown` and `yt-dlp`.

`uv sync` installs the PyTorch build recorded in `uv.lock`; it does not choose a different CUDA build for each machine. The standard PyPI build is GPU-enabled on Linux where supported. If that build does not work with your driver, use one of the alternatives below.

Alternatively, use uv with `requirements.txt`. This path asks uv to select a compatible PyTorch backend:

```bash
uv venv .venv
uv pip install --python .venv/bin/python --torch-backend auto -r requirements.txt
source .venv/bin/activate
uv pip install pip setuptools wheel
uv pip install --no-build-isolation chumpy==0.70
```

Or use Python and pip. First install the PyTorch and torchaudio build for your machine from the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install the project requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install wheel setuptools
python -m pip install --no-build-isolation chumpy==0.70
python -m pip install -r requirements.txt
```

The uv project targets Python 3.10. The `requirements.txt` paths do not use the lockfile. CUDA-enabled PyTorch wheels include their CUDA runtime; the NVIDIA driver must support that runtime.

Check GPU execution with `python -c "import torch; print((torch.ones(1, device='cuda') + 1).cpu())"`. If it fails, choose a compatible build from the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

---

### 0. Pretrained Models Setup
can download the pretrained model from here
https://drive.google.com/drive/folders/1rxyGPbro5uLAayhKOsSDhBH8dAq9W_20?usp=sharing

### 1. FLAME Model Files

Download the following files as described in [FLAME asset setup](pretrained_models/flame/README.md):

- `generic_model.pkl` — from **FLAME 2020**
- `FLAME_albedo_from_BFM.npz` — from the FLAME texture model
- `landmark_embedding.npy` — from the FLAME landmark embedding
- `FLAME_masks.pkl` — FLAME Vertex Masks, used by evaluation scripts

Place all files in `pretrained_models/flame/`:

```
pretrained_models/flame/
├── generic_model.pkl
├── FLAME_albedo_from_BFM.npz
├── landmark_embedding.npy
└── FLAME_masks.pkl
```

### 2. Audio Encoder (HuBERT)

The HuBERT encoder (`facebook/hubert-base-ls960`) is downloaded automatically from HuggingFace on first use and cached in `~/.cache/huggingface/`.

If HuBERT was downloaded to this project's local cache, select it before inference:

```bash
export HF_HOME="$PWD/pretrained_models/huggingface"
```

### 3. Trained MSMD Checkpoints

Download from the pretrained model folder linked above. The CelebV-Text download is at `pretrained_models/checkpoints/downloaded/celeb_v_text_dataset/`; pass that path as `--model_dir`. Other experiments can use this layout:

```
pretrained_models/checkpoints/
└── MSMD/
    ├── args.json
    └── checkpoints/
        └── iter_XXXXXX.pt
```

The checkpoint config points to `coef_stats.npz` inside the processed FLAME LMDB. The repository also includes a `coef_stats.npz` with matching coefficient dimensions, but its identity with the checkpoint's training copy has not been confirmed.

---

## Data Setup

Place your processed datasets under `data/`. The expected structure depends on the dataset type:

```
data/
├── coef_stats.npz                          # Coefficient statistics (mean/std)
├── FLAME_celebv-text/                      # CelebV-Text processed data
│   └── processed_flame_param/
│       └── flame_param_merged.lmdb/
└── FLAME_mead_ravdess/                     # MEAD + RAVDESS processed data
    ├── train_*.pickle
    └── val_*.pickle
```

See dataset preprocessing scripts in the original [DiffPoseTalk repository](https://github.com/DiffPoseTalk/DiffPoseTalk) for instructions on preparing `FLAME_celebv-text` and related datasets.

---

## Training

Training is a two-step process:

### Step 1: Train the Style Encoder

```bash
bash scripts/train_se.sh
```

Edit `scripts/train_se.sh` to set your `DATA_ROOT` and `STATS_FILE`. The checkpoint will be saved to `experiments/SE/<exp_name>-<timestamp>/`.

### Step 2: Train the Denoising Network

**MSMD model (paper):**
```bash
bash scripts/train_msmd.sh
```

**DiffPoseTalk baseline:**
```bash
bash scripts/train_dpt.sh
```

Edit the scripts to set `STYLE_ENC_CKPT` to the best checkpoint from Step 1. Checkpoints are saved to `experiments/dpt/<exp_name>-<timestamp>/`.

You can also run training directly:
```bash
python train_diffusion.py \
    --exp_name my_experiment \
    --data_root data/ \
    --dataset_type celebv-text-full+ravdess-FLMAE \
    --audio_model hubert \
    --fps 25 \
    --use_normalization \
    --stats_file data/coef_stats.npz \
    --help  # to see all options
```

---

## Inference

Run inference on a single audio file:

```bash
python inference.py \
    --model_dir pretrained_models/checkpoints/MSMD \
    --audio path/to/audio.wav \
    --output output_coefficients.npy \
    --device cuda
```

Optional arguments:
- `--checkpoint 0180000` — specify a checkpoint iteration (defaults to latest)
- `--shape_coef shape.npy` — FLAME shape coefficients [100,] (defaults to neutral)
- `--style_coef style_motion.npy` — motion sequence for style reference [T, D]
- `--cfg_scale 1.15` — classifier-free guidance scale

The output `.npy` file contains motion coefficients of shape `[n_frames, coef_dim]` where `coef_dim` is typically 67 (100 expression + 3 jaw, reduced for CelebV-Text models).

---

## Download Pretrained Model

You can download the pretrained model from here:


## Evaluation (Benchmark)

To run evaluation:

```bash
python benchmark_inference_for_eval.py \
    --model_dir experiments/dpt/<exp_name> \
    --checkpoint 0180000 \
    --dataset_type celebv-text-flmae-full \
    --data_root data/ \
    --stats_file data/coef_stats.npz \
    --output_dir results/
```

---

## Citation

If you use this code, please cite our paper:

```bibtex
@inproceedings{10.1145/3721238.3730672,
author = {Pan, Yifang and Singh, Karan and Hafemann, Luiz Gustavo},
title = {Model See Model Do: Speech-Driven Facial Animation with Style Control},
year = {2025},
isbn = {9798400715402},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3721238.3730672},
doi = {10.1145/3721238.3730672},
abstract = {Speech-driven 3D facial animation plays a key role in applications such as virtual avatars, gaming, and digital content creation. While existing methods have made significant progress in achieving accurate lip synchronization and generating basic emotional expressions, they often struggle to capture and effectively transfer nuanced performance styles. We propose a novel example-based generation framework that conditions a latent diffusion model on a reference style clip to produce highly expressive and temporally coherent facial animations. To address the challenge of accurately adhering to the style reference, we introduce a novel conditioning mechanism called style basis, which extracts key poses from the reference and additively guides the diffusion generation process to fit the style without compromising lip synchronization quality. This approach enables the model to capture subtle stylistic cues while ensuring that the generated animations align closely with the input speech. Extensive qualitative, quantitative, and perceptual evaluations demonstrate the effectiveness of our method in faithfully reproducing the desired style while achieving superior lip synchronization across various speech scenarios.},
booktitle = {Proceedings of the Special Interest Group on Computer Graphics and Interactive Techniques Conference Conference Papers},
articleno = {88},
numpages = {10},
keywords = {facial animation, diffusion model, animation system},
location = {
},
series = {SIGGRAPH Conference Papers '25}
}
```

This work builds on [DiffPoseTalk](https://github.com/DiffPoseTalk/DiffPoseTalk):

```bibtex
@inproceedings{diffposetalk2024,
  title={DiffPoseTalk: Speech-Driven Stylistic 3D Facial Animation and Head Pose Generation via Diffusion Models},
  author={Sun, Zhiyao and Lv, Tian and Ye, Sheng and Lin, Matthieu Gaetan and Sheng, Jenny and Wen, Yu-Hui and Yu, Minjing and Liu, Yong-Jin},
  booktitle={ACM SIGGRAPH 2024 Conference Papers},
  year={2024},
}
```

---

## License

See [LICENSE](LICENSE) for details. The FLAME model is subject to its own [license](https://flame.is.tue.mpg.de/modellicense.html).

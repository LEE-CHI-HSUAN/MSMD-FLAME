# Compare video expression trackers with MSMD

## How the two pipelines work

A FLAME expression coefficient weights a deformation of a common 3D face mesh.
The expression vector describes facial movement at one frame. Jaw rotation,
head rotation, and identity shape have separate parameters. Both trackers take
the same 25 FPS monocular RGB clip. SPECTRE predicts a sequence using a trained
network. FLAME Head Tracker fits a 3D mesh to landmarks detected in the clip.

```mermaid
flowchart LR
    V["Reference video at 25 FPS"] --> S["SPECTRE face crops and temporal prediction"]
    V --> H["FLAME Head Tracker landmark fitting"]
    S --> E50["50 expression coefficients and jaw rotation"]
    H --> E100["100 expression coefficients and jaw rotation"]
    E50 --> P["Pad, assemble, and normalize motion"]
    E100 --> P
    P --> X["106 motion channels per frame"]
    X --> Z["MSMD VAE2 style encoder"]
    Z --> D["Audio-driven MSMD generation"]
    A["Driving audio"] --> D
```

### SPECTRE predicts motion from neighboring frames

The adapter detects a face and landmarks in each frame and aligns a 224 × 224
RGB crop. DECA supplies an initial estimate. SPECTRE's temporal network predicts
corrections for the expression and jaw, which the adapter adds to that estimate.
Each prediction uses a five-frame context. The adapter overlaps chunks, drops
their unreliable edge predictions, and repeats the input endpoints to preserve
one output for each source frame. The released model estimates the first 50
FLAME expression coefficients and three jaw rotation values per frame.

SPECTRE's training uses a visual lip-reading feature loss to help preserve
speech articulation in reconstructed faces. During this benchmark, SPECTRE uses
the video frames alone. The audio enters later, at MSMD generation.
[SPECTRE paper](https://openaccess.thecvf.com/content/CVPR2023W/ABAW/papers/Filntisis_SPECTRE_Visual_Speech-Informed_Perceptual_3D_Facial_Expression_Reconstruction_From_Videos_CVPRW_2023_paper.pdf) · [Upstream demo](https://github.com/filby89/spectre/blob/0b339a8486ab0869466d145628be03c56eb6c2b9/demo.py)

### FLAME Head Tracker fits the mesh to landmarks

The tracker detects facial landmarks with MediaPipe. It uses MICA to estimate
identity shape and DECA to initialize the frame fit. In the landmark-fitting
mode used here, it estimates a shared identity from detections in the first
three frames, then iteratively adjusts FLAME and camera parameters so projected
mesh landmarks follow the observed landmarks. This mode enables the tracker's
temporal smoothing. The adapter reads the fitted 100 expression coefficients
and three jaw rotation values from each numbered output. Identity and camera
parameters are used in the fit. The benchmark passes expression and jaw to MSMD
and uses a fixed neutral identity for rendering.
[Upstream video tracking loop](https://github.com/PeizhiYan/flame-head-tracker/blob/v4.1/tracker_video.py) · [Upstream fitting code](https://github.com/PeizhiYan/flame-head-tracker/blob/v4.1/tracker_base.py)

### How both outputs become an MSMD reference

1. **Verify the coefficient basis.** The benchmark compares triangle indices,
   template vertices, and the expression deformation vectors in the actual
   FLAME assets. The SPECTRE check covers the first 50 expression components.
   The Head Tracker check covers all 100.
2. **Complete the motion vector.** MSMD expects `[100 expression, 3 jaw, 3 head]`.
   For SPECTRE, a raw zero fill leaves the missing deformation components at
   zero. A training-mean fill makes those components zero after normalization.
   Both fills leave the missing channels constant over time. The three head
   channels use training means for both trackers so the comparison focuses
   on expression and jaw.
3. **Normalize and encode.** Apply `(x - mean) / (std + 1e-9)` once per input
   channel with the supplied stats. The VAE2 encoder reads up to the first
   100 frames and returns a 256-dimensional style feature. The benchmark saves
   the VAE mean for comparison and conditions generation with a seeded sample.
   Generated coefficients are converted back to raw FLAME values for rendering.

The [extraction workflow](../msmd/preprocessing/extraction.py) coordinates video
preparation, tracking, basis verification, and coefficient export. The
[tracker workers](../msmd/preprocessing/workers/) run in their respective
upstream environments and communicate with the workflow through coefficient
files. The [benchmark workflow](../msmd/benchmark/comparison.py) handles
generation and rendering using the shared extraction stages and the existing
[inference helpers](../inference.py).

## What the comparison verifies

- **Tracking fidelity.** The source video and tracked mesh show whether the
  fitted motion follows the visible performance. The benchmark uses the same
  neutral shape and frontal camera for all mesh views. Mouth-opening
  correlation measures one part of the motion.
- **Effect of the extra 50 channels.** Compare the full 100-channel Head
  Tracker output with the same output reduced to 50 channels and padded.
  This holds the fitted first 50 channels and jaw fixed. Comparing padded Head
  Tracker against padded SPECTRE also includes differences between the
  trackers' expression and jaw estimates.
- **Checkpoint behavior.** With audio, render setup, and diffusion seed held
  fixed, the generated mesh shows how the model responds to each reference.
  Both trackers reconstructed mouth opening closely on the three clips.
  Generated motion followed the source less consistently. The repository
  stats produced large expression outliers, and the verified basis match
  establishes geometric compatibility only. Training-distribution compatibility
  still requires the exact training statistics and native reference motion.
  See the [comparison report](../tmp/expression-results/README.md).

## Export coefficients without running MSMD

`tools/video_to_coefficients.py` prepares the video at 25 FPS, runs one
tracker in its own Python environment, and checks the source FLAME basis
against the target basis. It accepts silent video and requires no MSMD checkpoint.

```bash
python tools/video_to_coefficients.py reference.mp4 \
    --backend spectre \
    --tracker-root "$SPECTRE_ROOT" --tracker-python "$SPECTRE_PYTHON" \
    --tracker-assets "$SPECTRE_ASSETS" \
    --source-flame "$SPECTRE_ROOT/data/FLAME2020/generic_model.pkl" \
    --target-flame pretrained_models/flame/generic_model.pkl \
    --output ./tmp/reference-coefficients
```

For Head Tracker, use `--backend flame-head-tracker`, the Head Tracker
interpreter and checkout, and its `models` directory for assets. Point
`--source-flame` at that directory's `FLAME2020/generic_model.pkl`.

`native.npz` contains the tracker expression and jaw estimates and their frame
indices. `motion_raw.npy` contains the assembled 106-channel motion.
Passing `--stats coef_stats.npz` also writes `motion_normalized.npy` and
fills the raw head channels with the supplied means. Without stats, the head
channels contain raw zeros. Expression padding defaults to raw zeros.
`--padding mean` requires stats. The manifest records which policy was used.

## Setup and run the comparison benchmark

Use separate Python environments and external checkouts for SPECTRE and FLAME
Head Tracker v4.1. Follow their upstream setup instructions, including the model
asset terms. The Head Tracker adapter uses upstream landmark fitting and its
standard DECA and MICA initialization. Install those weights in the locations
expected by the tracker. The reference runs used FLAME Head Tracker commit
`ec05a84` and SPECTRE commit `0b339a8486ab0869466d145628be03c56eb6c2b9`.
Keep Torch Hub weights in the tracker cache outside the source tree.
The SPECTRE adapter expects the weights at
`SPECTRE_ASSETS/spectre_model.tar` and the FLAME basis under its checkout's
`data/FLAME2020/generic_model.pkl`.

- [FLAME Head Tracker v4.1](https://github.com/PeizhiYan/flame-head-tracker/tree/v4.1)
- [SPECTRE](https://github.com/filby89/spectre)

Run from the MSMD repo with its own Python environment. Use absolute paths for
the asset environment variables. Choose a new run directory under `./tmp`. The benchmark
uses the CelebV-Text `0180000` checkpoint and FFmpeg with libx264. To verify
a single backend, pass `--backend spectre` or `--backend flame-head-tracker`.

```bash
export HF_HOME="$MSMD_ASSETS/pretrained_models/huggingface"
python tools/compare_expression.py \
    "$MSMD_ASSETS"/data/ravdess/references/{neutral,happy,angry}.mp4 \
    --model-dir "$MSMD_ASSETS/pretrained_models/checkpoints/downloaded/celeb_v_text_dataset" \
    --flame-model "$MSMD_ASSETS/pretrained_models/flame/generic_model.pkl" \
    --flame-landmarks "$MSMD_ASSETS/pretrained_models/flame/landmark_embedding.npy" \
    --stats "$MSMD_ASSETS/coef_stats.npz" \
    --spectre-root "$SPECTRE_ROOT" --spectre-python "$SPECTRE_PYTHON" --spectre-assets "$SPECTRE_ASSETS" \
    --tracker-root "$TRACKER_ROOT" --tracker-python "$TRACKER_PYTHON" --tracker-assets "$TRACKER_ROOT/models" \
    --output ./tmp/expression-run
```

The completed comparison is at `./tmp/expression-results/README.md`.

Pass the actual checkpoint training statistics through `--stats` when
available. The repository copy is suitable for a diagnostic run. Its match to
the checkpoint statistics remains unverified. The benchmark records stats and
asset hashes and preserves full-length raw and normalized motion. Each
`motion_normalized.npy` also works with the existing `inference.py --style_coef`
input. The renderer uses a fixed neutral identity and frontal camera. The
source panel retains its original head motion. The mesh panels isolate
expression and jaw.

Review each `comparison.mp4` for lip timing, closures, upper-face motion, and
jitter. Check `mesh_diagnostics.npz` for normalized mouth opening and
frame-to-frame displacement. Compare Tracker-100 with Tracker-50 under each
padding mode to measure the effect of the omitted channels. Then compare
Tracker-50 with SPECTRE under the matching mode. Read coverage, failures,
normalized outliers, and output differences in `report.json`. Differences
between generations measure conditioning sensitivity. Assess style fidelity
against the footage and, where available, native training-compatible motion.

```bash
python -m unittest discover -s tests
ruff check tools tests
```

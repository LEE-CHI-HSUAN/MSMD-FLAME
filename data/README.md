# Data Directory

Place your processed datasets here.

## Expected Structure

```
data/
├── coef_stats.npz                          # Coefficient statistics file
│                                           # (mean/std per coefficient dimension)
├── FLAME_celebv-text/                      # CelebV-Text FLAME parameters
│   └── processed_flame_param/
│       └── flame_param_merged.lmdb/
├── FLAME_mead_ravdess/                     # MEAD + RAVDESS FLAME parameters
│   ├── train_mead_ravdess_*.pickle
│   └── val_mead_ravdess_*.pickle
└── m2f_MEAD/                               # Raw MEAD audio (optional)
```

## Generating `coef_stats.npz`

Run the stats computation script on your LMDB dataset:

```bash
python -c "
from msmd.data.msmd_datasets import compute_incremental_stats
# See compute_stats.py for a full example
"
```

## BEAT2 for MSMD

`tools/prepare_beat2.py` downloads the BEAT2 English standard split and writes
25 fps FLAME motion and mono 16 kHz audio to `motion.lmdb`. It uses the
SMPL-X model published with EMAGE and a SMPL-X-to-FLAME vertex map to verify
the expression basis against MSMD's FLAME model. Head rotations compose the
SMPL-X joints from pelvis through head. Jaw rotations are local to the head.
The converter interpolates expressions linearly and rotations spherically.
It trims audio to the same duration from the start of the clip and skips pairs
whose original audio and motion lengths differ by more than 0.5 seconds.

The importer holds out whole speakers for validation and test and computes
`coef_stats.npz` from training frames. Both launchers accept the same dataset
configuration.

```bash
DATA_ROOT=data/beat2-msmd DATASET_TYPE=beat2-flame bash scripts/train_msmd.sh
DATA_ROOT=data/beat2-msmd DATASET_TYPE=beat2-flame bash scripts/train_msmd_multi_token.sh 4
```

# Task 3: Train MSMD with multi-token style conditioning

From the repository root, run:

```bash
bash scripts/train_msmd_multi_token.sh 4
```

This trains from scratch. No separate style encoder training is required.
Replace `4` with `1`, `2`, or `8` to change the number of style tokens.

For a custom [dataset location](README.MD#data-setup), set both paths when running the script.

```bash
DATA_ROOT="/path/to/datasets" STATS_FILE="/path/to/datasets/coef_stats.npz" \
    bash scripts/train_msmd_multi_token.sh 4
```

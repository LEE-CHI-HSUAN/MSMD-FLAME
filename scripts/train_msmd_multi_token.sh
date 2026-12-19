#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: bash scripts/train_msmd_multi_token.sh [1|2|4|8]" >&2
    exit 2
fi

token_count=${1-4}
case "$token_count" in
    1|2|4|8) ;;
    *)
        echo "Style token count must be 1, 2, 4, or 8." >&2
        exit 2
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
DATA_ROOT=${DATA_ROOT:-data/}
DATASET_TYPE=${DATASET_TYPE:-celebv-text-full+ravdess-FLMAE}
STATS_FILE=${STATS_FILE:-coef_stats.npz}
PYTHON_BIN=${PYTHON_BIN:-python}

exec "$PYTHON_BIN" train_diffusion.py \
    --exp_name "msmd_multi_token_l${token_count}" \
    --data_root "$DATA_ROOT" \
    --use_indicator \
    --use_cross_style \
    --use_vertex_space \
    --batch_size 16 \
    --num_of_basis 4 \
    --scheduler Warmup \
    --audio_model hubert \
    --style_enc_model_style vae2_qformer_multi_token \
    --style_token_count "$token_count" \
    --style_token_attention_heads 8 \
    --generator_model_style diffposetalk_static_dynamic_k_basis_no_head_alpha \
    --training_loss_style diffposetalk+vae \
    --dataset_type "$DATASET_TYPE" \
    --num_workers 4 \
    --d_style 256 \
    --l_kl_div 1E-7 \
    --l_smooth 1E1 \
    --max_iter 2000000 \
    --fps 25 \
    --prob_cross_style 0.5 \
    --use_normalization \
    --stats_file "$STATS_FILE"

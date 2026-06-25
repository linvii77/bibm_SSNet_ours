#!/usr/bin/env bash
# Quick smoke test: a few AMOS training iterations with n_filters=32.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export ECCV_ROOT="${ECCV_ROOT:-$HOME/Desktop/ECCV}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON="${PYTHON:-python}"
if command -v conda &>/dev/null; then
  PYTHON="${PYTHON:-$(conda run -n galoss which python 2>/dev/null || echo python)}"
fi

echo "===== AMOS 5% smoke test ====="
echo "ECCV_ROOT=$ECCV_ROOT"
echo "Python: $($PYTHON --version 2>&1)"

$PYTHON ./code/train_eccv_amos.py \
  --eccv_root "$ECCV_ROOT" \
  --split_labeled labeled_5p \
  --split_unlabeled unlabeled_5p \
  --split_eval eval \
  --max_iteration 5 \
  --base_lr 0.01 \
  --batch_size 4 \
  --labeled_bs 2 \
  --n_filters 32 \
  --gpu 0 \
  --seed 1337

echo "===== Smoke test PASSED ====="

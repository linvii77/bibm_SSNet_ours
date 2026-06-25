#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export ECCV_ROOT="${ECCV_ROOT:-$HOME/Desktop/ECCV}"

echo "ECCV_ROOT=${ECCV_ROOT}"
nvidia-smi || true

# AMOS semi-supervised (5% labeled)
python ./code/train_eccv_amos.py \
  --split_labeled labeled_5p \
  --split_unlabeled unlabeled_5p \
  --split_eval eval \
  --max_iteration 30000 \
  --base_lr 0.01 \
  --batch_size 4 \
  --labeled_bs 2 \
  --gpu 0 \
  --seed 1337

python ./code/test_eccv_amos.py \
  --split_labeled labeled_5p \
  --split_test test \
  --gpu 0

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export ECCV_ROOT="${ECCV_ROOT:-$HOME/Desktop/ECCV}"

echo "ECCV_ROOT=${ECCV_ROOT}"
nvidia-smi || true

# Synapse semi-supervised (20% labeled volumes -> labeled_20p slices)
python ./code/train_eccv_synapse.py \
  --split_labeled labeled_20p \
  --split_unlabeled unlabeled_20p \
  --split_val val \
  --gpu 0 \
  --seed 1337

python ./code/test_eccv_synapse.py \
  --split_labeled labeled_20p \
  --split_test test \
  --gpu 0

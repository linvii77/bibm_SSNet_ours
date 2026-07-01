#!/usr/bin/env bash
# Reproduce 4-metric evaluation using bundled best checkpoints.
set -euo pipefail

cd "$(dirname "$0")/.."
export ECCV_ROOT="${ECCV_ROOT:-$HOME/Desktop/ECCV}"

if [[ ! -d "$ECCV_ROOT" ]]; then
  echo "ERROR: ECCV_ROOT not found: $ECCV_ROOT"
  echo "Set ECCV_ROOT to your ECCV dataset path."
  exit 1
fi

TARGET="${1:-all}"
GPU="${2:-0}"

run_amos_fp2_ct() {
  echo "=== AMOS SSNet_FP2_CT 5% CT-only 4-metric eval (GPU $GPU, ~1.5-3h) ==="
  python ./code/eval_amos_4metrics.py \
    --exp SSNet_FP2_CT \
    --split_labeled labeled_5p_ct \
    --split_test test_ct \
    --gpu "$GPU"
  echo "-> model/AMOS_SSNet_FP2_CT_5p_ct/VNet/evaluation_4metrics.txt"
}

run_synapse() {
  echo "=== Synapse 20% 4-metric eval (GPU $GPU) ==="
  python ./code/eval_synapse_4metrics.py --split_labeled labeled_20p --gpu "$GPU"
  echo "-> model/Synapse_SSNet_20p/unet/evaluation_4metrics.txt"
}

run_synapse_fp2() {
  echo "=== Synapse SSNet_FP2 20% 4-metric eval (GPU $GPU) ==="
  python ./code/eval_synapse_4metrics.py \
    --exp SSNet_FP2 \
    --split_labeled labeled_20p \
    --split_test test \
    --gpu "$GPU"
  echo "-> model/Synapse_SSNet_FP2_20p/unet/evaluation_4metrics.txt"
}

run_amos() {
  echo "=== AMOS 5% 4-metric eval (GPU $GPU, ~2-3h) ==="
  python ./code/eval_amos_4metrics.py --split_labeled labeled_5p --gpu "$GPU"
  echo "-> model/AMOS_SSNet_5p/VNet/evaluation_4metrics.txt"
}

case "$TARGET" in
  amos_fp2_ct)  run_amos_fp2_ct ;;
  synapse_fp2)  run_synapse_fp2 ;;
  synapse)      run_synapse ;;
  amos)         run_amos ;;
  all)          run_amos_fp2_ct; run_synapse_fp2; run_synapse; run_amos ;;
  *)
    echo "Usage: $0 [amos_fp2_ct|synapse_fp2|synapse|amos|all] [gpu_id]"
    exit 1
    ;;
esac

echo "Done. See RESULTS.md and reproducibility/REPRODUCTION_INDEX.md for reference numbers."

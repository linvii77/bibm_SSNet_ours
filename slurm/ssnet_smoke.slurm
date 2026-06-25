#!/bin/bash
#SBATCH --job-name=ssnet_smoke
#SBATCH --partition=gpua800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== SS-Net smoke test: $(date) on $(hostname) ====="

ROOT=/gpfs/work/aac/yuangluo22/SS-Net-eccv
cd "$ROOT"
mkdir -p slurm_logs model

source slurm/hpc_env.sh
bash slurm/setup_hpc_data.sh
python scripts/verify_eccv_data.py

python ./code/train_eccv_synapse.py \
  --split_labeled labeled_20p \
  --split_unlabeled unlabeled_20p \
  --split_val val \
  --max_iterations 2 \
  --gpu 0 \
  --seed 1337

python ./code/train_eccv_amos.py \
  --split_labeled labeled_5p \
  --split_unlabeled unlabeled_5p \
  --split_eval eval \
  --max_iteration 2 \
  --gpu 0 \
  --seed 1337

echo "===== SS-Net smoke test passed: $(date) ====="

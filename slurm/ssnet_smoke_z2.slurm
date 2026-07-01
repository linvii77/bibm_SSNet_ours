#!/bin/bash
#SBATCH --job-name=ssnet_smoke_z2
#SBATCH --partition=gpua800
#SBATCH --account=siqihuang_fyp
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/aac/zimuzhang2302/SS-Net-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/zimuzhang2302/SS-Net-eccv/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== SS-Net smoke test z2: $(date) on $(hostname) ====="

ROOT=/gpfs/work/aac/zimuzhang2302/SS-Net-eccv
cd "$ROOT"
mkdir -p slurm_logs model

source slurm/hpc_env_z2.sh
bash slurm/setup_hpc_data_z2.sh

python scripts/verify_eccv_data.py

python ./code/train_eccv_synapse.py \
  --split_labeled labeled_20p \
  --split_unlabeled unlabeled_20p \
  --split_val val \
  --max_iterations 2 \
  --gpu 0 \
  --seed 1337

echo "===== SS-Net smoke test z2 passed: $(date) ====="

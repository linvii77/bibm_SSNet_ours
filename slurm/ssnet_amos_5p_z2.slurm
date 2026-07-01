#!/bin/bash
#SBATCH --job-name=ssnet_amos5p_z2
#SBATCH --partition=gpua800
#SBATCH --account=siqihuang_fyp
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=/gpfs/work/aac/zimuzhang2302/SS-Net-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/zimuzhang2302/SS-Net-eccv/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== SS-Net AMOS 5% z2 start: $(date) on $(hostname) ====="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"

ROOT=/gpfs/work/aac/zimuzhang2302/SS-Net-eccv
cd "$ROOT"
mkdir -p slurm_logs model

source slurm/hpc_env_z2.sh
bash slurm/setup_hpc_data_z2.sh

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

echo "===== SS-Net AMOS 5% z2 done: $(date) ====="
cat ./model/AMOS_SSNet_5p/VNet/performance_test.txt 2>/dev/null || true

#!/bin/bash
#SBATCH --job-name=ssnet_amos5p
#SBATCH --partition=gpua800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== SS-Net AMOS 5% start: $(date) on $(hostname) ====="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"

ROOT=/gpfs/work/aac/yuangluo22/SS-Net-eccv
cd "$ROOT"
mkdir -p slurm_logs model

source slurm/hpc_env.sh
bash slurm/setup_hpc_data.sh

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

echo "===== SS-Net AMOS 5% done: $(date) ====="
cat ./model/AMOS_SSNet_5p/VNet/performance_test.txt

#!/bin/bash
#SBATCH --job-name=ssnet_syn20p
#SBATCH --partition=gpua800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== SS-Net Synapse 20% start: $(date) on $(hostname) ====="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"

ROOT=/gpfs/work/aac/yuangluo22/SS-Net-eccv
cd "$ROOT"
mkdir -p slurm_logs model

source slurm/hpc_env.sh
bash slurm/setup_hpc_data.sh

python ./code/train_eccv_synapse.py \
  --split_labeled labeled_20p \
  --split_unlabeled unlabeled_20p \
  --split_val val \
  --max_iterations 30000 \
  --batch_size 24 \
  --labeled_bs 12 \
  --gpu 0 \
  --seed 1337

python ./code/test_eccv_synapse.py \
  --split_labeled labeled_20p \
  --split_test test \
  --gpu 0

echo "===== SS-Net Synapse 20% done: $(date) ====="
cat ./model/Synapse_SSNet_20p/unet/performance_test.txt

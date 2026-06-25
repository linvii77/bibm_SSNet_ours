#!/bin/bash
#SBATCH --job-name=ssnet_amos_test
#SBATCH --partition=gpua800
#SBATCH --qos=4a800
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.out
#SBATCH --error=/gpfs/work/aac/yuangluo22/SS-Net-eccv/slurm_logs/%x_%j.err

set -euo pipefail

echo "===== SS-Net AMOS test-only start: $(date) on $(hostname) ====="
ROOT=/gpfs/work/aac/yuangluo22/SS-Net-eccv
cd "$ROOT"
source slurm/hpc_env.sh
bash slurm/setup_hpc_data.sh

python ./code/test_eccv_amos.py \
  --split_labeled labeled_5p \
  --split_test test \
  --gpu 0

echo "===== SS-Net AMOS test done: $(date) ====="
cat ./model/AMOS_SSNet_5p/VNet/performance_test.txt

#!/bin/bash
#SBATCH --job-name=ssnet_amos_fp2_ct_z2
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
echo "===== SS-Net+FP2 AMOS 5% CT-only start: $(date) on $(hostname) ====="
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"

ROOT=/gpfs/work/aac/zimuzhang2302/SS-Net-eccv
cd "$ROOT"
mkdir -p slurm_logs model
source slurm/hpc_env_z2.sh
bash slurm/setup_hpc_data_z2.sh

python ./code/train_eccv_amos.py \
  --exp SSNet_FP2_CT \
  --split_labeled labeled_5p_ct \
  --split_unlabeled unlabeled_5p_ct \
  --split_eval eval_ct \
  --max_iteration 30000 \
  --base_lr 0.01 \
  --batch_size 4 \
  --labeled_bs 2 \
  --gpu 0 \
  --seed 1337 \
  --lambda_sac 0.05 \
  --lambda_cdba 0.05 \
  --lambda_var 0.2 \
  --vapl_warmup 6000 \
  --variation_warmup 6000 \
  --embedding_dim 256 \
  --max_samples_per_class 200

python ./code/eval_amos_4metrics.py \
  --exp SSNet_FP2_CT \
  --split_labeled labeled_5p_ct \
  --split_test test_ct \
  --gpu 0

echo "===== SS-Net+FP2 AMOS 5% CT-only done: $(date) ====="
cat ./model/AMOS_SSNet_FP2_CT_5p_ct/VNet/evaluation_4metrics.txt 2>/dev/null || true

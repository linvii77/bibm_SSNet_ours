#!/bin/bash
# Deploy SS-Net-eccv to XJTLU HPC and submit Synapse 20% + AMOS 5% jobs.
# Usage: HPC_PASS='your_password' bash deploy_to_hpc.sh
set -euo pipefail

HPC_USER="yuangluo22"
HPC_HOST="login.hpc.xjtlu.edu.cn"
HPC_DIR="/gpfs/work/aac/yuangluo22/SS-Net-eccv"
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"
ECCV_LOCAL="${ECCV_LOCAL:-$HOME/Desktop/ECCV}"

if [ -z "${HPC_PASS:-}" ]; then
    echo "Set HPC_PASS environment variable, e.g. HPC_PASS='...' bash deploy_to_hpc.sh"
    exit 1
fi

SSH="sshpass -p ${HPC_PASS} ssh -o StrictHostKeyChecking=no ${HPC_USER}@${HPC_HOST}"
RSYNC_SSH="sshpass -p ${HPC_PASS} ssh -o StrictHostKeyChecking=no"

echo "Syncing code to ${HPC_USER}@${HPC_HOST}:${HPC_DIR} ..."
rsync -avz -e "${RSYNC_SSH}" --delete \
  --exclude '.git' \
  --exclude 'model/' \
  --exclude 'slurm_logs/' \
  --exclude 'ECCV/' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  "${LOCAL_DIR}/" "${HPC_USER}@${HPC_HOST}:${HPC_DIR}/"

echo "Syncing split files from ${ECCV_LOCAL} ..."
${SSH} "mkdir -p ${HPC_DIR}/ECCV/synapse_splits ${HPC_DIR}/ECCV/amos_splits"
rsync -avz -e "${RSYNC_SSH}" \
  "${ECCV_LOCAL}/synapse_splits/" "${HPC_USER}@${HPC_HOST}:${HPC_DIR}/ECCV/synapse_splits/"
rsync -avz -e "${RSYNC_SSH}" \
  "${ECCV_LOCAL}/amos_splits/" "${HPC_USER}@${HPC_HOST}:${HPC_DIR}/ECCV/amos_splits/"

echo "Setting up data links and submitting jobs ..."
${SSH} bash -s <<'REMOTE'
set -euo pipefail
ROOT=/gpfs/work/aac/yuangluo22/SS-Net-eccv
cd "$ROOT"
chmod +x slurm/*.sh deploy_to_hpc.sh train_eccv_*.sh
bash slurm/setup_hpc_data.sh
mkdir -p slurm_logs
SMOKE_ID=$(sbatch --parsable slurm/ssnet_smoke.slurm)
SYN_ID=$(sbatch --parsable --dependency=afterok:${SMOKE_ID} slurm/ssnet_synapse_20p.slurm)
AMOS_ID=$(sbatch --parsable --dependency=afterok:${SMOKE_ID} slurm/ssnet_amos_5p.slurm)
echo "Smoke job:   ${SMOKE_ID}"
echo "Synapse job: ${SYN_ID} (after smoke)"
echo "AMOS job:    ${AMOS_ID} (after smoke)"
squeue -u yuangluo22
REMOTE

echo "Done. Monitor: ssh ${HPC_USER}@${HPC_HOST} 'squeue -u yuangluo22'"

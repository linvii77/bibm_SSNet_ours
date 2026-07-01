#!/usr/bin/env bash
# Watch the AMOS SSNet_FP2_CT HPC job, then pull checkpoints and run local 4-metric eval.
set -euo pipefail

INTERVAL="${INTERVAL:-600}"
HPC_USER="${HPC_USER:-zimuzhang2302}"
HPC_HOST="${HPC_HOST:-xeclogin.hpc.xjtlu.edu.cn}"
HPC_ROOT="${SSNET_HPC_ROOT:-/gpfs/work/aac/zimuzhang2302/SS-Net-eccv}"
JOB_ID="${JOB_ID:-39924}"
JOB_NAME="${JOB_NAME:-ssnet_amos_fp2_ct_z2}"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_ECCV_ROOT="${ECCV_ROOT:-/home/xjtluaiac2024/Desktop/ECCV}"
SNAPSHOT_REL="model/AMOS_SSNet_FP2_CT_5p_ct/VNet"
LOG_DIR="${LOCAL_ROOT}/logs"
LOG_FILE="${LOG_DIR}/amos_fp2_ct_watch_eval.log"
TABLE_FILE="${LOCAL_ROOT}/model/AMOS_SSNet_FP2_CT_5p_ct/VNet/evaluation_4metrics.md"

mkdir -p "${LOG_DIR}" "${LOCAL_ROOT}/${SNAPSHOT_REL}"

SSH_OPTS=(-o StrictHostKeyChecking=no -o ConnectTimeout=15)
if [ -n "${HPC_PASS_FILE:-}" ]; then
  SSH=(sshpass -f "${HPC_PASS_FILE}" ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
  SCP=(sshpass -f "${HPC_PASS_FILE}" scp -o StrictHostKeyChecking=no)
elif [ -n "${HPC_PASS:-}" ]; then
  SSH=(sshpass -p "${HPC_PASS}" ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
  SCP=(sshpass -p "${HPC_PASS}" scp -o StrictHostKeyChecking=no)
else
  SSH=(ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
  SCP=(scp -o StrictHostKeyChecking=no)
fi

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"
}

remote() {
  "${SSH[@]}" "$@"
}

job_state() {
  remote "squeue -j ${JOB_ID} -h -o '%T' 2>/dev/null || true"
}

remote_status() {
  remote "cd '${HPC_ROOT}' && \
    echo 'queue='\"\$(squeue -j ${JOB_ID} -h -o '%i %j %T %M %R' 2>/dev/null || true)\" && \
    echo 'latest='\"\$(grep -a 'iteration ' slurm_logs/${JOB_NAME}_${JOB_ID}.out 2>/dev/null | tail -1)\" && \
    echo 'val='\"\$(grep -a 'eval_mean_dice' slurm_logs/${JOB_NAME}_${JOB_ID}.out 2>/dev/null | tail -1)\" && \
    echo 'best='\"\$(find ${SNAPSHOT_REL} -maxdepth 1 -name '*dice*.pth' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)\""
}

pull_checkpoint() {
  log "Pulling checkpoint directory from HPC..."
  mkdir -p "${LOCAL_ROOT}/${SNAPSHOT_REL}"
  "${SCP[@]}" "${HPC_USER}@${HPC_HOST}:${HPC_ROOT}/${SNAPSHOT_REL}/VNet_best_model.pth" "${LOCAL_ROOT}/${SNAPSHOT_REL}/"
  "${SCP[@]}" "${HPC_USER}@${HPC_HOST}:${HPC_ROOT}/${SNAPSHOT_REL}/VNet_final_model.pth" "${LOCAL_ROOT}/${SNAPSHOT_REL}/" 2>/dev/null || true
  "${SCP[@]}" "${HPC_USER}@${HPC_HOST}:${HPC_ROOT}/${SNAPSHOT_REL}/log.txt" "${LOCAL_ROOT}/${SNAPSHOT_REL}/" 2>/dev/null || true
}

wait_for_gpu() {
  while true; do
    if nvidia-smi >/dev/null 2>&1; then
      log "Local GPU is visible."
      return 0
    fi
    log "Local GPU not visible yet; retrying in ${INTERVAL}s."
    sleep "${INTERVAL}"
  done
}

format_table() {
  local result="${LOCAL_ROOT}/${SNAPSHOT_REL}/evaluation_4metrics.txt"
  awk '
    BEGIN {
      print "| Class | DSC | ASD | HD95 | NSD |";
      print "|---|---:|---:|---:|---:|";
    }
    /^[-]+$/ { next }
    /^Class/ { next }
    /^Mean/ {
      dsc=$2; sub("DSC=","",dsc);
      hd=$3; sub("HD95=","",hd);
      nsd=$4; sub("NSD=","",nsd);
      asd=$5; sub("ASD=","",asd);
      printf "| **Mean** | **%.2f** | **%.2f** | **%.2f** | **%.2f** |\n", dsc, asd, hd, nsd;
      next;
    }
    NF >= 5 {
      dsc=$(NF-3); hd=$(NF-2); nsd=$(NF-1); asd=$NF;
      name=$1;
      for (i=2; i<=NF-4; i++) name=name" "$i;
      printf "| %s | %.1f | %.1f | %.1f | %.1f |\n", name, dsc, asd, hd, nsd;
    }
  ' "${result}" > "${TABLE_FILE}"
  log "Saved markdown table -> ${TABLE_FILE}"
}

run_eval() {
  log "Starting local AMOS FP2 CT 4-metric eval..."
  cd "${LOCAL_ROOT}"
  ECCV_ROOT="${LOCAL_ECCV_ROOT}" python code/eval_amos_4metrics.py \
    --eccv_root "${LOCAL_ECCV_ROOT}" \
    --exp SSNet_FP2_CT \
    --split_labeled labeled_5p_ct \
    --split_test test_ct \
    --gpu "${GPU:-0}" 2>&1 | tee -a "${LOG_FILE}"
  format_table
}

log "Watcher started: job=${JOB_ID} interval=${INTERVAL}s"
while true; do
  status="$(remote_status 2>&1 || true)"
  log "${status}"
  state="$(job_state | tr -d '[:space:]')"
  if [ -z "${state}" ]; then
    log "Job ${JOB_ID} is no longer in squeue; checking final Slurm state."
    final_state="$(remote "sacct -j ${JOB_ID} --format=State -n 2>/dev/null | head -1 | awk '{print \$1}'" | tr -d '[:space:]' || true)"
    log "Final state: ${final_state:-unknown}"
    if [ "${final_state:-}" = "COMPLETED" ]; then
      pull_checkpoint
      wait_for_gpu
      run_eval
      log "Watcher complete."
      exit 0
    fi
    log "Job ended but was not COMPLETED; not running eval."
    exit 1
  fi
  sleep "${INTERVAL}"
done

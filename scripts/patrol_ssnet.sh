#!/usr/bin/env bash
# Patrol Synapse + AMOS SS-Net jobs every N minutes. Logs to logs/patrol_ssnet.log
set -euo pipefail

INTERVAL="${INTERVAL:-600}"   # seconds, default 10 min
HPC_USER="${HPC_USER:-zimuzhang2302}"
HPC_HOST="${HPC_HOST:-xeclogin.hpc.xjtlu.edu.cn}"
ROOT="${SSNET_HPC_ROOT:-/gpfs/work/aac/zimuzhang2302/SS-Net-eccv}"
SYN_MAX=30000
AMOS_MAX=30000

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_FILE="${PROJECT_DIR}/logs/patrol_ssnet.log"
mkdir -p "${PROJECT_DIR}/logs"

SSH_OPTS=(-o StrictHostKeyChecking=no -o ConnectTimeout=15)
if [ -n "${HPC_PASS_FILE:-}" ]; then
  SSH=(sshpass -f "${HPC_PASS_FILE}" ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
elif [ -n "${HPC_PASS:-}" ]; then
  SSH=(sshpass -p "${HPC_PASS}" ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
else
  SSH=(ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
fi

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

draw_bar() {
  local iter=$1 max=$2
  local pct=0 filled=0
  [ "$max" -gt 0 ] && [ "$iter" -gt 0 ] && pct=$((iter * 100 / max))
  filled=$((pct / 2)); [ "$filled" -gt 50 ] && filled=50
  local bar empty
  bar=$(printf '%*s' "$filled" '' | tr ' ' '#')
  empty=$(printf '%*s' $((50 - filled)) '' | tr ' ' '-')
  printf '[%s%s] %d/%d (%d%%)' "$bar" "$empty" "$iter" "$max" "$pct"
}

patrol_once() {
  local remote_script
  remote_script=$(cat <<REMOTE
ROOT="${ROOT}"
SYN_MAX=${SYN_MAX}
AMOS_MAX=${AMOS_MAX}
echo "===QUEUE==="
squeue -u ${HPC_USER} -o '%.10i %.9j %.8T %.10M' 2>/dev/null | grep -E 'JOBID|ssnet_' || echo '(no ssnet jobs)'
echo "===SYNAPSE==="
syn=\$(ls -t \${ROOT}/slurm_logs/ssnet_syn*.out 2>/dev/null | head -1)
if [ -n "\$syn" ]; then
  echo "log=\$syn"
  grep 'iteration ' "\$syn" 2>/dev/null | tail -1
  grep 'mean_dice' "\$syn" 2>/dev/null | tail -1
  sacct -j \$(basename "\$syn" | sed 's/.*_\\([0-9]*\\)\\.out/\\1/') --format=State,Elapsed -n 2>/dev/null | head -1 || true
else echo 'no synapse log'
fi
echo "===AMOS==="
amos=\$(ls -t \${ROOT}/slurm_logs/ssnet_amos*.out 2>/dev/null | head -1)
if [ -n "\$amos" ]; then
  echo "log=\$amos"
  grep 'iteration ' "\$amos" 2>/dev/null | tail -1
  sacct -j \$(basename "\$amos" | sed 's/.*_\\([0-9]*\\)\\.out/\\1/') --format=State,Elapsed -n 2>/dev/null | head -1 || true
  tail -1 \${ROOT}/slurm_logs/ssnet_amos*.err 2>/dev/null | cut -c1-80 || true
  find \${ROOT}/model -path '*/VNet/*best*.pth' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || echo 'no best ckpt yet'
else echo 'no amos log'
fi
echo "===DONE==="
REMOTE
)

  local out
  out=$("${SSH[@]}" bash -s <<< "$remote_script" 2>&1) || {
    log "ERROR: SSH failed"
    return 1
  }

  log "---------- patrol ----------"
  log "$out" | while IFS= read -r line; do
    [ -n "$line" ] && log "  $line"
  done

  local syn_iter amos_iter syn_loss amos_loss syn_dice
  syn_iter=$(echo "$out" | grep -A5 '===SYNAPSE===' | grep 'loss_dice' | tail -1 | sed -n 's/.*iteration \([0-9]*\).*/\1/p')
  syn_loss=$(echo "$out" | grep -A5 '===SYNAPSE===' | grep 'loss_dice' | tail -1 | sed -n 's/.*loss_dice: \([^,]*\).*/\1/p')
  syn_dice=$(echo "$out" | grep -A5 '===SYNAPSE===' | grep 'mean_dice' | tail -1 | sed -n 's/.*mean_dice : \([^ ]*\).*/\1/p')
  amos_iter=$(echo "$out" | grep -A8 '===AMOS===' | grep 'loss_dice' | tail -1 | sed -n 's/.*iteration \([0-9]*\).*/\1/p')
  amos_loss=$(echo "$out" | grep -A8 '===AMOS===' | grep 'loss_dice' | tail -1 | sed -n 's/.*loss_dice: \([^,]*\).*/\1/p')

  if [ -n "$syn_iter" ]; then
    log "  Synapse $(draw_bar "${syn_iter}" "$SYN_MAX") loss_dice=${syn_loss:-?} val_dice=${syn_dice:-?}"
  fi
  if [ -n "$amos_iter" ]; then
    log "  AMOS    $(draw_bar "${amos_iter}" "$AMOS_MAX") loss_dice=${amos_loss:-?}"
  fi

  if echo "$out" | grep -qE 'FAILED|CANCELLED|TIMEOUT'; then
    log "  WARNING: a job may have failed — check slurm_logs on HPC"
  fi
  if echo "$out" | grep -q 'no ssnet jobs'; then
    log "  NOTE: no ssnet jobs in queue — training may have finished or stopped"
  fi
}

log "Patrol started (interval=${INTERVAL}s, log=${LOG_FILE})"
while true; do
  patrol_once || true
  sleep "$INTERVAL"
done

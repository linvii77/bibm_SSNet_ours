#!/usr/bin/env bash
# Dual progress bars for Synapse 20% and AMOS 5% SS-Net experiments on HPC.
# Usage: bash scripts/watch_ssnet_progress.sh
#        HPC_PASS='...' bash scripts/watch_ssnet_progress.sh   # if no SSH key

set -euo pipefail

HPC_USER="${HPC_USER:-zimuzhang2302}"
HPC_HOST="${HPC_HOST:-xeclogin.hpc.xjtlu.edu.cn}"
ROOT="${SSNET_HPC_ROOT:-/gpfs/work/aac/zimuzhang2302/SS-Net-eccv}"
INTERVAL="${INTERVAL:-5}"

SYN_MAX=30000
AMOS_MAX=30000

SSH_OPTS=(-o StrictHostKeyChecking=no -o ConnectTimeout=10)
if [ -n "${HPC_PASS_FILE:-}" ]; then
  SSH=(sshpass -f "${HPC_PASS_FILE}" ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
elif [ -n "${HPC_PASS:-}" ]; then
  SSH=(sshpass -p "${HPC_PASS}" ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
else
  SSH=(ssh "${SSH_OPTS[@]}" "${HPC_USER}@${HPC_HOST}")
fi

remote() {
  "${SSH[@]}" "$@"
}

draw_bar() {
  local name="$1" iter="$2" max="$3" loss="$4" extra="${5:-}"
  local pct=0
  if [ "$max" -gt 0 ] && [ "$iter" -gt 0 ]; then
    pct=$((iter * 100 / max))
  fi
  local filled=$((pct / 2))
  [ "$filled" -gt 50 ] && filled=50
  local bar empty
  bar=$(printf '%*s' "$filled" '' | tr ' ' '#')
  empty=$(printf '%*s' $((50 - filled)) '' | tr ' ' '-')
  printf "  %-7s [%s%s] %6d / %d  (%3d%%)  loss_dice=%-8s %s\n" \
    "$name" "$bar" "$empty" "$iter" "$max" "$pct" "$loss" "$extra"
}

parse_latest() {
  local log="$1"
  remote "grep -a 'iteration ' '${log}' 2>/dev/null | tail -1" 2>/dev/null || true
}

parse_val() {
  local log="$1" key="$2"
  remote "grep -a '${key}' '${log}' 2>/dev/null | tail -1" 2>/dev/null || true
}

job_status() {
  remote "squeue -u ${HPC_USER} -h -o '%j %T %M' 2>/dev/null | grep -E 'ssnet_syn|ssnet_amo' || true"
}

while true; do
  syn_log=$(remote "ls -t ${ROOT}/slurm_logs/ssnet_syn*.out 2>/dev/null | head -1" || true)
  amos_log=$(remote "ls -t ${ROOT}/slurm_logs/ssnet_amos*.out 2>/dev/null | head -1" || true)

  syn_line=$( [ -n "$syn_log" ] && parse_latest "$syn_log" || echo "" )
  amos_line=$( [ -n "$amos_log" ] && parse_latest "$amos_log" || echo "" )

  syn_iter=$(echo "$syn_line" | sed -n 's/.*iteration \([0-9]*\).*/\1/p')
  syn_loss=$(echo "$syn_line" | sed -n 's/.*loss_dice: \([^,]*\).*/\1/p')
  amos_iter=$(echo "$amos_line" | sed -n 's/.*iteration \([0-9]*\).*/\1/p')
  amos_loss=$(echo "$amos_line" | sed -n 's/.*loss_dice: \([^,]*\).*/\1/p')

  syn_val=$( [ -n "$syn_log" ] && parse_val "$syn_log" "mean_dice" || echo "" )
  amos_val=$( [ -n "$amos_log" ] && parse_val "$amos_log" "eval_mean_dice" || echo "" )
  syn_dice=$(echo "$syn_val" | sed -n 's/.*mean_dice : \([^ ]*\).*/\1/p')
  amos_dice=$(echo "$amos_val" | sed -n 's/.*eval_mean_dice : \([^ ]*\).*/\1/p')

  syn_extra=""
  amos_extra=""
  [ -n "$syn_dice" ] && syn_extra="val_dice=${syn_dice}"
  [ -n "$amos_dice" ] && amos_extra="best_dice=${amos_dice}"

  clear || true
  echo "SS-Net ECCV  |  $(date '+%Y-%m-%d %H:%M:%S')  |  refresh every ${INTERVAL}s"
  echo "========================================================================"
  echo "  Jobs:"
  remote "squeue -u ${HPC_USER} -o '%.10i %.9j %.8T %.10M %.6D %R' 2>/dev/null | grep -E 'JOBID|ssnet_' || echo '    (no ssnet jobs in queue)'" || echo "    (SSH failed)"
  echo "------------------------------------------------------------------------"
  draw_bar "Synapse" "${syn_iter:-0}" "$SYN_MAX" "${syn_loss:--}" "$syn_extra"
  draw_bar "AMOS"    "${amos_iter:-0}" "$AMOS_MAX" "${amos_loss:--}" "$amos_extra"
  echo "------------------------------------------------------------------------"
  echo "  Logs:"
  echo "    Synapse: ${syn_log:-N/A}"
  echo "    AMOS:    ${amos_log:-N/A}"
  echo ""
  echo "  Ctrl+C to exit"

  sleep "$INTERVAL"
done

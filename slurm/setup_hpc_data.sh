#!/bin/bash
# Link ECCV data on HPC (read-only). Split txt files are synced from local Desktop/ECCV.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ALL_DATA="/gpfs/work/aac/yuangluo22/hpc_download/all-data"
ECCV_ROOT="${ROOT}/ECCV"

mkdir -p "${ECCV_ROOT}"

ln -sfn "${ALL_DATA}/Synapse" "${ECCV_ROOT}/Synapse"
ln -sfn "/gpfs/work/aac/yuangluo22/DHC-main/amos_data/npy" "${ECCV_ROOT}/AMOS"

if [ ! -d "${ECCV_ROOT}/synapse_splits" ] || [ -z "$(ls -A "${ECCV_ROOT}/synapse_splits"/*.txt 2>/dev/null)" ]; then
    echo "ERROR: missing ${ECCV_ROOT}/synapse_splits/*.txt (sync from local ECCV via deploy_to_hpc.sh)"
    exit 1
fi
if [ ! -d "${ECCV_ROOT}/amos_splits" ] || [ -z "$(ls -A "${ECCV_ROOT}/amos_splits"/*.txt 2>/dev/null)" ]; then
    echo "ERROR: missing ${ECCV_ROOT}/amos_splits/*.txt (sync from local ECCV via deploy_to_hpc.sh)"
    exit 1
fi

echo "ECCV_ROOT=${ECCV_ROOT}"
echo "Synapse h5 count: $(ls "${ECCV_ROOT}/Synapse"/*.h5 2>/dev/null | wc -l)"
echo "AMOS npy pairs: $(ls "${ECCV_ROOT}/AMOS"/*_image.npy 2>/dev/null | wc -l)"
echo "synapse splits: $(ls "${ECCV_ROOT}/synapse_splits"/*.txt | wc -l)"
echo "amos splits: $(ls "${ECCV_ROOT}/amos_splits"/*.txt | wc -l)"
wc -l "${ECCV_ROOT}/synapse_splits/labeled_20p.txt" "${ECCV_ROOT}/amos_splits/labeled_5p.txt"

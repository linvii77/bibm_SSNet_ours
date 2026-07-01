#!/bin/bash
# Link ECCV data on HPC for zimuzhang2302
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
ECCV_ROOT="${ROOT}/ECCV"

mkdir -p "${ECCV_ROOT}"

# Synapse: uploaded via rsync (no shared copy available)
if [ ! -d "${ECCV_ROOT}/Synapse" ]; then
    echo "ERROR: ${ECCV_ROOT}/Synapse not found. Sync from local Desktop/ECCV."
    exit 1
fi

if [ ! -d "${ECCV_ROOT}/synapse_splits" ] || [ -z "$(ls -A "${ECCV_ROOT}/synapse_splits"/*.txt 2>/dev/null)" ]; then
    echo "ERROR: missing ${ECCV_ROOT}/synapse_splits/*.txt"
    exit 1
fi

echo "ECCV_ROOT=${ECCV_ROOT}"
echo "Synapse h5 count: $(ls "${ECCV_ROOT}/Synapse"/*.h5 2>/dev/null | wc -l)"
echo "synapse splits: $(ls "${ECCV_ROOT}/synapse_splits"/*.txt | wc -l)"
wc -l "${ECCV_ROOT}/synapse_splits/labeled_20p.txt"

if [ -d "${ECCV_ROOT}/AMOS" ]; then
    echo "AMOS npy pairs: $(ls "${ECCV_ROOT}/AMOS"/*_image.npy 2>/dev/null | wc -l)"
    if [ -d "${ECCV_ROOT}/amos_splits" ]; then
        echo "amos splits: $(ls "${ECCV_ROOT}/amos_splits"/*.txt | wc -l)"
        wc -l "${ECCV_ROOT}/amos_splits/labeled_5p.txt"
    fi
fi

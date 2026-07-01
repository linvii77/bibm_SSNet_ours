#!/bin/bash
# SS-Net ECCV conda env for zimuzhang2302 on XJTLU HPC (uses existing dhc env)

module load anaconda3/2023.09-0-none-none-3te2njg
source activate dhc

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f "${CONDA_PREFIX}/.ssnet_eccv_ready" ]; then
    echo "Installing SS-Net extra dependencies into dhc env..."
    pip install h5py==3.8.0 MedPy==0.4.0 tensorboardX==2.6.5 \
        scikit-image==0.19.3 nibabel==4.0.2 SimpleITK==2.2.1 -q
    touch "${CONDA_PREFIX}/.ssnet_eccv_ready"
fi

export ECCV_ROOT="${ECCV_ROOT:-${ROOT}/ECCV}"
export PYTHONPATH="${ROOT}/code:${PYTHONPATH:-}"

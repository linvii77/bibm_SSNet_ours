#!/bin/bash
# SS-Net ECCV conda env on XJTLU HPC

source /gpfs/spack/opt/linux-rocky8-icelake/gcc-8.5.0/miniconda3-22.11.1-l4fo6takdpx5xewhp463xsqr4jcd73dx/etc/profile.d/conda.sh

ENV_NAME=ssnet_eccv

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Creating ${ENV_NAME} env (python 3.8)..."
    conda create -n "${ENV_NAME}" python=3.8 -y
fi
conda activate "${ENV_NAME}"

if [ ! -f "${CONDA_PREFIX}/.ssnet_eccv_ready" ]; then
    echo "Installing SS-Net dependencies..."
    pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
        --extra-index-url https://download.pytorch.org/whl/cu113
    pip install -r requirements-hpc.txt
    touch "${CONDA_PREFIX}/.ssnet_eccv_ready"
fi

export ECCV_ROOT="${ECCV_ROOT:-/gpfs/work/aac/yuangluo22/SS-Net-eccv/ECCV}"
export PYTHONPATH="$(pwd)/code:${PYTHONPATH:-}"
python -c "
import torch, h5py
from medpy import metric
assert torch.cuda.is_available(), 'CUDA not available'
print('ssnet_eccv env OK | torch', torch.__version__, '| GPU', torch.cuda.get_device_name(0))
print('ECCV_ROOT =', __import__('os').environ.get('ECCV_ROOT'))
"

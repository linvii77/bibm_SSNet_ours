# SS-Net Reproduction Index

Last updated: 2026-07-02

This file is the single entry point for the reproduced SS-Net experiments in this workspace.
For a shorter Chinese result table, see `RESULTS.md`.

## Main Result To Report

Best reproduced AMOS result is `SSNet_FP2_CT` on AMOS CT-only 5% labeled split.

| Experiment | Dataset | Split | Best checkpoint | DSC | ASD | HD95 | NSD |
|---|---|---|---|---:|---:|---:|---:|
| SSNet_FP2_CT | AMOS CT-only | labeled_5p_ct / test_ct | `model/AMOS_SSNet_FP2_CT_5p_ct/VNet/VNet_best_model.pth` | 51.26 | 36.21 | 41.72 | 55.84 |
| SSNet | AMOS | labeled_5p / test | `model/AMOS_SSNet_5p/VNet/VNet_best_model.pth` | 30.87 | 52.91 | 69.97 | 33.45 |
| SSNet_FP2 | Synapse | labeled_20p / test | `model/Synapse_SSNet_FP2_20p/unet/unet_best_model.pth` | 51.68 | 13.85 | 36.14 | 58.13 |
| SSNet | Synapse | labeled_20p / test | `model/Synapse_SSNet_20p/unet/unet_best_model.pth` | 49.22 | 18.80 | 40.31 | 55.62 |

## Best Weights

| Experiment | Weight file | Size | SHA256 |
|---|---|---:|---|
| AMOS SSNet_FP2_CT 5% CT-only best | `model/AMOS_SSNet_FP2_CT_5p_ct/VNet/VNet_best_model.pth` | 145 MB | `96d9455843b77cc372bc1eaba555ef083cc5f7db87ae495df34a538751021337` |
| AMOS SSNet 5% best | `model/AMOS_SSNet_5p/VNet/VNet_best_model.pth` | 145 MB | `e3d37197195ef788bf171db1c7ddd183427d3e7521f4f8443288b23115a34400` |
| Synapse SSNet 20% best | `model/Synapse_SSNet_20p/unet/unet_best_model.pth` | 7.3 MB | `692c2b4eea348455b7201a764bc7b62f7ac152646bdc94ffea3c2b0dfe57f194` |
| Synapse SSNet_FP2 20% best | `model/Synapse_SSNet_FP2_20p/unet/unet_best_model.pth` | 7.3 MB | `890247c45e93899ac9e3c42cdc8546f708d490b74645512e02a8b9a9558ab41d` |

## Data Splits

Actual split files used by the reproduced runs have been copied into this repo under `reproducibility/splits/`.

AMOS CT-only split:

| Split | Original file | Repo copy | Cases |
|---|---|---|---:|
| labeled_5p_ct | `/home/xjtluaiac2024/Desktop/ECCV/amos_splits/labeled_5p_ct.txt` | `reproducibility/splits/amos/labeled_5p_ct.txt` | 7 |
| unlabeled_5p_ct | `/home/xjtluaiac2024/Desktop/ECCV/amos_splits/unlabeled_5p_ct.txt` | `reproducibility/splits/amos/unlabeled_5p_ct.txt` | 175 |
| eval_ct | `/home/xjtluaiac2024/Desktop/ECCV/amos_splits/eval_ct.txt` | `reproducibility/splits/amos/eval_ct.txt` | 18 |
| test_ct | `/home/xjtluaiac2024/Desktop/ECCV/amos_splits/test_ct.txt` | `reproducibility/splits/amos/test_ct.txt` | 100 |

Synapse split used by the code path:

| Split | Original file | Repo copy | Cases |
|---|---|---|---:|
| labeled_20p | `/home/xjtluaiac2024/Desktop/ECCV/synapse_splits/labeled_20p.txt` | `reproducibility/splits/synapse/labeled_20p.txt` | 4 |
| unlabeled_20p | `/home/xjtluaiac2024/Desktop/ECCV/synapse_splits/unlabeled_20p.txt` | `reproducibility/splits/synapse/unlabeled_20p.txt` | 16 |
| eval | `/home/xjtluaiac2024/Desktop/ECCV/synapse_splits/eval.txt` | `reproducibility/splits/synapse/eval.txt` | 4 |
| test | `/home/xjtluaiac2024/Desktop/ECCV/synapse_splits/test.txt` | `reproducibility/splits/synapse/test.txt` | 6 |

Split checksums:

| File | SHA256 |
|---|---|
| `reproducibility/splits/amos/eval_ct.txt` | `df087cd71f39f1a82e87d1da3082312b67e650c781aa7b527d25bc2287925757` |
| `reproducibility/splits/amos/labeled_5p_ct.txt` | `c6e056277b73009898ee00cabc250b9fa62ca92db75ac4dfaa8b9756254a3eca` |
| `reproducibility/splits/amos/test_ct.txt` | `129efe22c6e7ba09f1a742aa5a80928ebb3aa848c9e754d350ac0adc729a2b88` |
| `reproducibility/splits/amos/unlabeled_5p_ct.txt` | `8975f2ad0accd8589a931c37d7c03685f4c80e8e1ee279da97e6484abc940287` |
| `reproducibility/splits/synapse/eval.txt` | `d4778f3ee0d6b1bb3b2f6ef627f7632eb84f0e9a85660facd1bbe3f9b47f93f0` |
| `reproducibility/splits/synapse/labeled_20p.txt` | `a449d9c1f47c5465774305ecfe85f6dd43a867468158fe971f3e6a3f39b8cc1f` |
| `reproducibility/splits/synapse/test.txt` | `6daace84a47a37a42f48bed0e05876430745932ea925d5d5b3420313f7c04a06` |
| `reproducibility/splits/synapse/unlabeled_20p.txt` | `31aabfadb1b7b363d8c020fd6f408976cc205c23b5e78a65be1abf77847b3efd` |

## Detailed AMOS SSNet_FP2_CT Result

Source: `model/AMOS_SSNet_FP2_CT_5p_ct/VNet/evaluation_4metrics.txt`

| Class | DSC | ASD | HD95 | NSD |
|---|---:|---:|---:|---:|
| Spleen | 88.2 | 2.5 | 8.8 | 89.3 |
| Right Kidney | 85.5 | 4.6 | 8.9 | 89.3 |
| Left Kidney | 89.0 | 1.7 | 5.8 | 93.0 |
| Gallbladder | 7.0 | 119.0 | 119.0 | 7.0 |
| Esophagus | 0.0 | 128.0 | 128.0 | 0.0 |
| Liver | 90.2 | 3.0 | 11.0 | 87.0 |
| Stomach | 57.8 | 5.2 | 20.3 | 59.7 |
| Aorta | 81.4 | 2.7 | 10.3 | 84.9 |
| IVC | 67.3 | 2.1 | 8.1 | 76.4 |
| Pancreas | 55.7 | 3.9 | 12.2 | 64.6 |
| Right Adrenal | 0.0 | 128.0 | 128.0 | 0.0 |
| Left Adrenal | 35.4 | 7.5 | 12.6 | 58.5 |
| Duodenum | 45.6 | 5.7 | 16.2 | 56.3 |
| Bladder | 62.7 | 5.2 | 12.4 | 68.7 |
| Prostate/Uterus | 3.0 | 124.2 | 124.2 | 3.0 |
| **Mean** | **51.26** | **36.21** | **41.72** | **55.84** |

## Detailed Synapse SSNet_FP2 Result

Source: `model/Synapse_SSNet_FP2_20p/unet/evaluation_4metrics.txt`

| Class | DSC | ASD | HD95 | NSD |
|---|---:|---:|---:|---:|
| Aorta | 79.7 | 20.9 | 64.8 | 71.2 |
| Gallbladder | 65.1 | 8.0 | 30.4 | 73.4 |
| Spleen | 64.2 | 21.1 | 63.6 | 66.5 |
| Left Kidney | 26.6 | 12.3 | 27.1 | 32.0 |
| Right Kidney | 62.5 | 1.4 | 5.3 | 79.8 |
| Liver | 88.8 | 17.0 | 69.3 | 77.0 |
| Stomach | 24.5 | 21.5 | 61.7 | 30.3 |
| Pancreas | 83.7 | 2.2 | 13.7 | 89.5 |
| Duodenum | 67.1 | 5.8 | 15.8 | 72.5 |
| Portal Vein | 44.6 | 5.0 | 15.3 | 59.6 |
| Vena Cava | 24.7 | 4.4 | 29.8 | 34.9 |
| Left Adrenal | 32.6 | 1.1 | 9.3 | 53.2 |
| Right Adrenal | 7.7 | 59.3 | 63.6 | 15.9 |
| **Mean** | **51.68** | **13.85** | **36.14** | **58.13** |

## From-Zero Reproduction Checklist

Assumed data root:

```bash
export ECCV_ROOT=/home/xjtluaiac2024/Desktop/ECCV
```

Expected data layout:

```text
$ECCV_ROOT/AMOS/*_image.npy
$ECCV_ROOT/AMOS/*_label.npy
$ECCV_ROOT/amos_splits/*.txt
$ECCV_ROOT/Synapse/*.h5
$ECCV_ROOT/synapse_splits/*.txt
```

Install dependencies:

```bash
pip install -r requirements.txt
```

PyTorch must be installed separately for the local CUDA version. The local successful eval used the existing conda PyTorch environment and RTX 4090D.

Verify data before training:

```bash
python scripts/verify_eccv_data.py
```

Reproduce the best AMOS FP2 CT-only training on HPC:

```bash
sbatch slurm/ssnet_amos5p_fp2_ct_z2.slurm
```

The Slurm script runs:

```bash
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
```

Evaluate AMOS FP2 CT-only locally from the repository root:

```bash
ECCV_ROOT=/home/xjtluaiac2024/Desktop/ECCV \
python code/eval_amos_4metrics.py \
  --eccv_root /home/xjtluaiac2024/Desktop/ECCV \
  --exp SSNet_FP2_CT \
  --split_labeled labeled_5p_ct \
  --split_test test_ct \
  --gpu 0
```

Important: run evaluation from the repository root, not from `code/`, because the evaluation scripts write/read `./model/...`.

Evaluate Synapse FP2 if needed from the repository root:

```bash
ECCV_ROOT=/home/xjtluaiac2024/Desktop/ECCV \
python code/eval_synapse_4metrics.py \
  --exp SSNet_FP2 \
  --split_labeled labeled_20p \
  --split_test test \
  --gpu 0
```

## Important Files

Training and evaluation:

| Purpose | File |
|---|---|
| AMOS training entry | `code/train_eccv_amos.py` |
| AMOS four-metric evaluation | `code/eval_amos_4metrics.py` |
| Synapse training entry | `code/train_eccv_synapse.py` |
| Synapse four-metric evaluation | `code/eval_synapse_4metrics.py` |
| 3D patch inference | `code/utils/test_3d_patch.py` |
| Validation helpers | `code/utils/val_eccv.py`, `code/utils/val_2d.py` |

Model and FP2 logic:

| Purpose | File |
|---|---|
| VNet backbone | `code/networks/VNet.py` |
| UNet backbone | `code/networks/unet.py` |
| Model factory | `code/networks/net_factory.py` |
| FP2 fused proxy loss | `code/utils/fused_proxy.py` |
| Contrastive losses | `code/utils/contrastive_losses.py` |
| Feature memory | `code/utils/feature_memory.py` |
| Common losses | `code/utils/losses.py` |

Data:

| Purpose | File |
|---|---|
| ECCV data reader | `code/dataloaders/eccv_io.py` |
| ECCV datasets | `code/dataloaders/eccv_dataset.py` |
| Generic SS-Net dataset/sampler | `code/dataloaders/dataset.py` |
| Data verification | `scripts/verify_eccv_data.py` |

HPC and monitoring:

| Purpose | File |
|---|---|
| Best AMOS FP2 CT-only Slurm job | `slurm/ssnet_amos5p_fp2_ct_z2.slurm` |
| HPC environment setup | `slurm/hpc_env_z2.sh` |
| HPC data checks/links | `slurm/setup_hpc_data_z2.sh` |
| 10-minute watcher and local eval handoff | `scripts/watch_amos_fp2_ct_then_eval.sh` |
| SS-Net progress patrol | `scripts/watch_ssnet_progress.sh`, `scripts/patrol_ssnet.sh` |

## Run Notes

- HPC AMOS FP2 CT-only job was `39924`.
- Slurm final state was `COMPLETED`, exit code `0:0`.
- Best validation checkpoint appeared at `iter_29000_dice_0.4980`.
- Final training iteration reached `30000`.
- Local AMOS four-metric eval completed on RTX 4090D in `1:28:27`.
- The initial watcher tried to evaluate from `code/` and failed to find `./model/...`; the successful final eval was rerun from the repository root.

# SS-Net ECCV Baseline Reproduction

基于 [SS-Net](https://github.com/ycwu1997/SS-Net) 在 ECCV Challenge 数据划分上的复现，包含 **Synapse 20%** 与 **AMOS 5%** 两个实验的完整代码、最佳权重与评估结果。

详细指标见 **[RESULTS.md](RESULTS.md)**。

## 环境

- Python 3.8+
- PyTorch 1.8+ / CUDA 11.x
- 单卡 GPU（训练 Synapse ~数小时，AMOS ~20h）

```bash
pip install -r requirements.txt
# PyTorch 需按 CUDA 版本单独安装
```

## 数据准备

将 ECCV 数据集放到本地，并设置环境变量：

```bash
export ECCV_ROOT=/path/to/ECCV
```

目录结构应包含：

```
ECCV/
├── Synapse/
│   ├── data/          # npz slices
│   └── splits/        # labeled_20p.txt, unlabeled_20p.txt, val.txt, test.txt
└── AMOS/
    ├── imagesTr/, imagesVa/, imagesTs/
    ├── labelsTr/, labelsVa/, labelsTs/
    └── splits/        # labeled_5p.txt, unlabeled_5p.txt, eval.txt, test.txt
```

HPC 部署可参考 `deploy_to_hpc.sh` 与 `slurm/setup_hpc_data.sh`。

## 快速评估（使用仓库内最佳权重）

仓库已包含训练好的最佳权重，可直接复现测试结果：

```bash
# Synapse 四指标 (DSC, HD95, NSD, ASD)
bash scripts/reproduce_eval.sh synapse

# AMOS 四指标（约 2–3 小时）
bash scripts/reproduce_eval.sh amos
```

## 从头训练

### Synapse 20%

```bash
bash train_eccv_synapse.sh
# 或 HPC: sbatch slurm/ssnet_synapse_20p.slurm
```

### AMOS 5%

```bash
bash train_eccv_amos.sh
# 或 HPC: sbatch slurm/ssnet_amos_5p.slurm
```

## 最佳权重

| 实验 | 路径 |
|------|------|
| Synapse 20% | `model/Synapse_SSNet_20p/unet/unet_best_model.pth` |
| AMOS 5% | `model/AMOS_SSNet_5p/VNet/VNet_best_model.pth` |

> 大文件通过 Git LFS 托管。

## 关键训练超参

| 参数 | Synapse | AMOS |
|------|---------|------|
| split | labeled_20p / unlabeled_20p | labeled_5p / unlabeled_5p |
| network | UNet 2D | VNet 3D (n_filters=32) |
| max_iterations | 30000 | 30000 |
| base_lr | 0.01 | 0.01 |
| seed | 1337 | 1337 |

## 目录结构

```
├── code/                  # 训练、测试、评估脚本
│   ├── train_eccv_synapse.py
│   ├── train_eccv_amos.py
│   ├── test_eccv_synapse.py
│   ├── test_eccv_amos.py
│   ├── eval_synapse_4metrics.py
│   ├── eval_amos_4metrics.py
│   ├── dataloaders/
│   ├── networks/
│   └── utils/
├── model/                 # 最佳权重与评估输出
├── scripts/               # 辅助脚本
├── slurm/                 # HPC Slurm 作业
├── RESULTS.md             # 详细实验结果表
└── requirements.txt
```

## 引用

```bibtex
@inproceedings{wu2022exploring,
  title={Exploring Smoothness and Class-Separation for Semi-supervised Medical Image Segmentation},
  author={Wu, Yicheng and Wu, Zhonghua and Wu, Qianyi and Ge, Zongyuan and Cai, Jianfei},
  booktitle={MICCAI},
  pages={34--43},
  year={2022}
}
```

## 致谢

代码改编自 [SS-Net](https://github.com/ycwu1997/SS-Net)、[MC-Net](https://github.com/ycwu1997/MC-Net) 等开源项目。

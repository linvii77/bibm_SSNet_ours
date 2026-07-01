# SS-Net ECCV Ours Reproduction

本仓库整理了 SS-Net 在 ECCV Synapse / AMOS 数据划分上的复现代码、最佳权重、数据划分文件和最终评估结果。

最重要的入口文件：

| 文件 | 用途 |
|---|---|
| `reproducibility/REPRODUCTION_INDEX.md` | 完整复现索引：最佳权重、split、checksum、运行命令、重要文件清单 |
| `RESULTS.md` | 结果速查表：总体指标和逐类指标 |
| `reproducibility/DETAILED_CLASS_RESULTS.md` | 逐类结果归档 |

## 结论

当前最佳复现结果是 **AMOS CT-only 5% labeled split 的 SSNet_FP2_CT**：

| Experiment | Dataset | Best checkpoint | DSC | HD95 | NSD | ASD |
|---|---|---|---:|---:|---:|---:|
| SSNet_FP2_CT | AMOS CT-only 5% | `model/AMOS_SSNet_FP2_CT_5p_ct/VNet/VNet_best_model.pth` | 51.26 | 41.72 | 55.84 | 36.21 |

## 环境

- Python 3.8+
- PyTorch / CUDA 版本按本机或 HPC GPU 安装
- 其他依赖：

```bash
pip install -r requirements.txt
```

> `.pth` 权重通过 Git LFS 托管。重新 clone 后请确认执行过 `git lfs pull`。

## 数据准备

设置 ECCV 数据根目录：

```bash
export ECCV_ROOT=/path/to/ECCV
```

本次复现使用的实际 split 已归档在 `reproducibility/splits/`。从零复现时，请保证 `$ECCV_ROOT` 至少包含：

```text
$ECCV_ROOT/AMOS/*_image.npy
$ECCV_ROOT/AMOS/*_label.npy
$ECCV_ROOT/amos_splits/*.txt
$ECCV_ROOT/Synapse/*.h5
$ECCV_ROOT/synapse_splits/*.txt
```

验证数据：

```bash
python scripts/verify_eccv_data.py
```

## 快速评估

从仓库根目录运行：

```bash
# 推荐主结果：AMOS SSNet_FP2_CT 5% CT-only
bash scripts/reproduce_eval.sh amos_fp2_ct 0

# 其他归档结果
bash scripts/reproduce_eval.sh amos 0
bash scripts/reproduce_eval.sh synapse 0
bash scripts/reproduce_eval.sh synapse_fp2 0
```

## 从头训练

主结果对应的 HPC 训练脚本：

```bash
sbatch slurm/ssnet_amos5p_fp2_ct_z2.slurm
```

脚本核心参数：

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

## 目录结构

```text
code/                 训练、评估、模型、数据读取代码
model/                已归档的最佳权重和评估输出
reproducibility/      split 文件、完整复现索引、逐类结果
scripts/              数据检查、评估复现、监控脚本
slurm/                HPC 环境和训练作业脚本
RESULTS.md            结果速查表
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

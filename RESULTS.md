# SS-Net ECCV 复现实验结果汇总

本文档汇总 **Synapse 20%** 与 **AMOS 5%** 两个半监督分割实验的完整配置、最佳权重与测试指标（DSC / HD95 / NSD / ASD）。

- 方法：SS-Net（MICCAI 2022）
- 数据划分：ECCV Challenge splits
- 随机种子：`1337`
- 训练迭代：30,000
- 学习率：`base_lr = 0.01`（无 step decay）
- 评估约定：与 DHC / ECCV 一致；NSD 使用 τ = 2.0 mm

---

## 1. 实验配置总览

| 项目 | Synapse 20% | AMOS 5% |
|------|-------------|---------|
| 任务 | 2D 腹部 CT 多器官分割 | 3D 腹部 CT 多器官分割 |
| 网络 | UNet (`unet`) | VNet (`vnet`, `n_filters=32`) |
| 有标比例 | 20% volumes → `labeled_20p` | 5% cases → `labeled_5p` |
| 无标划分 | `unlabeled_20p` | `unlabeled_5p` |
| Batch size | 24（labeled 12） | 4（labeled 2） |
| Patch size | 256×256 | 96×96×96 |
| HPC Job ID | 1486424 | 1491021 |
| 最佳验证 Dice | — | 28.11% @ iter 23400 |
| 最佳权重路径 | `model/Synapse_SSNet_20p/unet/unet_best_model.pth` | `model/AMOS_SSNet_5p/VNet/VNet_best_model.pth` |
| 权重大小 | 7.3 MB | 145 MB |

---

## 2. 总体测试指标（四指标）

| 数据集 | Mean DSC (%) | Mean HD95 (mm) | Mean NSD (%) | Mean ASD (mm) |
|--------|-------------|----------------|--------------|---------------|
| **Synapse 20%** | **49.22** | **40.31** | **55.62** | **18.80** |
| **AMOS 5%** | **30.87** | **69.97** | **33.45** | **52.91** |

> AMOS 的 `performance_test.txt`（仅 DSC/HD95）报告 overall mean dice = **29.61%**，mean HD95 = **29.10**；四指标脚本对空类/缺失器官采用 ECCV 约定处理，均值与 per-class 表略有差异，**以 `evaluation_4metrics.txt` 为准**。

---

## 3. Synapse 20% — 逐类结果

测试集：ECCV `test` split，13 个器官类别。

| # | 器官 (Class) | DSC (%) | HD95 (mm) | NSD (%) | ASD (mm) |
|---|--------------|---------|-----------|---------|----------|
| 1 | Aorta | 70.0 | 42.0 | 70.9 | 13.3 |
| 2 | Gallbladder | 62.0 | 60.4 | 63.7 | 43.0 |
| 3 | Spleen | 59.5 | 43.9 | 69.4 | 24.3 |
| 4 | Left Kidney | 43.3 | 48.6 | 52.4 | 31.5 |
| 5 | Right Kidney | 44.7 | 7.0 | 64.8 | 2.4 |
| 6 | Liver | 87.0 | 77.6 | 69.7 | 19.1 |
| 7 | Stomach | 45.3 | 38.4 | 45.5 | 19.6 |
| 8 | Pancreas | 68.4 | 17.8 | 75.4 | 1.9 |
| 9 | Duodenum | 51.4 | 25.9 | 59.3 | 7.5 |
| 10 | Portal Vein | 41.3 | 36.3 | 48.5 | 4.2 |
| 11 | Vena Cava | 23.1 | 41.1 | 32.7 | 11.0 |
| 12 | Left Adrenal | 38.8 | 26.7 | 62.2 | 22.2 |
| 13 | Right Adrenal | 4.9 | 58.6 | 8.3 | 44.3 |
| | **Mean** | **49.22** | **40.31** | **55.62** | **18.80** |

原始输出：`model/Synapse_SSNet_20p/unet/evaluation_4metrics.txt`

---

## 4. AMOS 5% — 逐类结果

测试集：120 cases（ECCV `test` split），15 个器官类别。

| # | 器官 (Class) | DSC (%) | HD95 (mm) | NSD (%) | ASD (mm) |
|---|--------------|---------|-----------|---------|----------|
| 1 | Spleen | 42.1 | 93.6 | 44.6 | 40.3 |
| 2 | Right Kidney | 45.7 | 70.8 | 48.3 | 32.3 |
| 3 | Left Kidney | 49.2 | 74.3 | 53.4 | 29.8 |
| 4 | Gallbladder | 6.7 | 119.5 | 6.7 | 119.5 |
| 5 | Esophagus | 0.0 | 128.0 | 0.0 | 128.0 |
| 6 | Liver | 80.6 | 34.6 | 74.0 | 9.4 |
| 7 | Stomach | 36.9 | 34.1 | 39.4 | 9.8 |
| 8 | Aorta | 58.8 | 21.1 | 61.2 | 6.6 |
| 9 | IVC | 27.3 | 32.1 | 35.2 | 13.9 |
| 10 | Pancreas | 36.3 | 23.4 | 42.7 | 7.8 |
| 11 | Right Adrenal | 0.0 | 128.0 | 0.0 | 128.0 |
| 12 | Left Adrenal | 0.0 | 128.0 | 0.0 | 128.0 |
| 13 | Duodenum | 9.1 | 29.9 | 20.5 | 15.1 |
| 14 | Bladder | 51.2 | 28.7 | 56.7 | 21.5 |
| 15 | Prostate/Uterus | 19.2 | 103.5 | 19.2 | 103.5 |
| | **Mean** | **30.87** | **69.97** | **33.45** | **52.91** |

原始输出：`model/AMOS_SSNet_5p/VNet/evaluation_4metrics.txt`

### 4.1 AMOS 快速测试（DSC + HD95 only）

来自 `model/AMOS_SSNet_5p/VNet/performance_test.txt`：

| 指标 | 值 |
|------|-----|
| Overall mean Dice | 29.61% |
| Overall mean HD95 | 29.10 mm |
| 测试 case 数 | 120 |

逐类 DSC / HD95（class id 对应 AMOS 标注）：

| Class | 器官 | DSC (%) | HD95 (mm) | 有效 case 数 |
|-------|------|---------|-----------|-------------|
| 1 | Spleen | 42.1 | 93.6 | 120 |
| 2 | Right Kidney | 46.5 | 67.7 | 118 |
| 3 | Left Kidney | 49.2 | 74.3 | 120 |
| 4 | Gallbladder | 0.0 | — | 112 |
| 5 | Esophagus | 0.0 | — | 120 |
| 6 | Liver | 80.6 | 34.6 | 120 |
| 7 | Stomach | 37.3 | 33.3 | 119 |
| 8 | Aorta | 58.8 | 21.1 | 120 |
| 9 | IVC | 27.3 | 32.1 | 120 |
| 10 | Pancreas | 36.3 | 23.4 | 120 |
| 11 | Right Adrenal | 0.0 | — | 120 |
| 12 | Left Adrenal | 0.0 | — | 120 |
| 13 | Duodenum | 9.2 | 29.0 | 119 |
| 14 | Bladder | 57.0 | 14.1 | 99 |
| 15 | Prostate/Uterus | 0.0 | — | 97 |

---

## 5. 参考基线（供对比）

| 方法 | 数据集 | Mean DSC | HD95 | NSD | ASD |
|------|--------|----------|------|-----|-----|
| AdSH | AMOS 5% | 38.22% | 60.15 | 41.36% | 49.13 |
| DHC | AMOS 5% | ~38–42% | — | — | — |
| **本复现 SS-Net** | AMOS 5% | **30.87%** | **69.97** | **33.45%** | **52.91** |
| **本复现 SS-Net** | Synapse 20% | **49.22%** | **40.31** | **55.62%** | **18.80** |

---

## 6. 复现评估命令

```bash
export ECCV_ROOT=/path/to/ECCV   # 需包含 Synapse/AMOS 数据与 split 文件

# Synapse 四指标
cd code && python eval_synapse_4metrics.py --gpu 0

# AMOS 四指标（约 2–3 小时，120 cases）
cd code && python eval_amos_4metrics.py --gpu 0
```

完整训练与测试流程见 [README.md](README.md)。

---

## 7. 文件索引

| 文件 | 说明 |
|------|------|
| `model/Synapse_SSNet_20p/unet/unet_best_model.pth` | Synapse 最佳权重 |
| `model/Synapse_SSNet_20p/unet/evaluation_4metrics.txt` | Synapse 四指标原始输出 |
| `model/AMOS_SSNet_5p/VNet/VNet_best_model.pth` | AMOS 最佳权重 |
| `model/AMOS_SSNet_5p/VNet/evaluation_4metrics.txt` | AMOS 四指标原始输出 |
| `model/AMOS_SSNet_5p/VNet/performance_test.txt` | AMOS DSC/HD95 逐 case 详情 |
| `slurm/ssnet_synapse_20p.slurm` | Synapse HPC 训练脚本 |
| `slurm/ssnet_amos_5p.slurm` | AMOS HPC 训练脚本 |

---

*生成日期：2026-06-25*

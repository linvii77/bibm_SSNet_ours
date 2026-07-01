# SS-Net 复现实验结果速查

生成日期：2026-07-02

评估指标顺序：`DSC / HD95 / NSD / ASD`。除 HD95 / ASD 外，DSC 和 NSD 均为百分比。NSD 使用 `tau = 2.0 mm`。

完整权重、split、checksum 和从零复现命令见 `reproducibility/REPRODUCTION_INDEX.md`。

## 1. 总体结果

| 推荐级别 | Experiment | Dataset | Split | Best checkpoint | DSC | HD95 | NSD | ASD |
|---|---|---|---|---|---:|---:|---:|---:|
| 主结果 | SSNet_FP2_CT | AMOS CT-only | `labeled_5p_ct` / `test_ct` | `model/AMOS_SSNet_FP2_CT_5p_ct/VNet/VNet_best_model.pth` | 51.26 | 41.72 | 55.84 | 36.21 |
| 对照 | SSNet | AMOS | `labeled_5p` / `test` | `model/AMOS_SSNet_5p/VNet/VNet_best_model.pth` | 30.87 | 69.97 | 33.45 | 52.91 |
| 对照 | SSNet_FP2 | Synapse | `labeled_20p` / `test` | `model/Synapse_SSNet_FP2_20p/unet/unet_best_model.pth` | 51.68 | 36.14 | 58.13 | 13.85 |
| 对照 | SSNet | Synapse | `labeled_20p` / `test` | `model/Synapse_SSNet_20p/unet/unet_best_model.pth` | 49.22 | 40.31 | 55.62 | 18.80 |

## 2. 最佳权重

| Experiment | Weight file | Size | SHA256 |
|---|---|---:|---|
| AMOS SSNet_FP2_CT 5% CT-only | `model/AMOS_SSNet_FP2_CT_5p_ct/VNet/VNet_best_model.pth` | 145 MB | `96d9455843b77cc372bc1eaba555ef083cc5f7db87ae495df34a538751021337` |
| AMOS SSNet 5% | `model/AMOS_SSNet_5p/VNet/VNet_best_model.pth` | 145 MB | `e3d37197195ef788bf171db1c7ddd183427d3e7521f4f8443288b23115a34400` |
| Synapse SSNet_FP2 20% | `model/Synapse_SSNet_FP2_20p/unet/unet_best_model.pth` | 7.3 MB | `890247c45e93899ac9e3c42cdc8546f708d490b74645512e02a8b9a9558ab41d` |
| Synapse SSNet 20% | `model/Synapse_SSNet_20p/unet/unet_best_model.pth` | 7.3 MB | `692c2b4eea348455b7201a764bc7b62f7ac152646bdc94ffea3c2b0dfe57f194` |

## 3. 数据划分

AMOS CT-only 主结果：

| Split | Repo copy | Cases |
|---|---|---:|
| `labeled_5p_ct` | `reproducibility/splits/amos/labeled_5p_ct.txt` | 7 |
| `unlabeled_5p_ct` | `reproducibility/splits/amos/unlabeled_5p_ct.txt` | 175 |
| `eval_ct` | `reproducibility/splits/amos/eval_ct.txt` | 18 |
| `test_ct` | `reproducibility/splits/amos/test_ct.txt` | 100 |

Synapse 20%：

| Split | Repo copy | Cases |
|---|---|---:|
| `labeled_20p` | `reproducibility/splits/synapse/labeled_20p.txt` | 4 |
| `unlabeled_20p` | `reproducibility/splits/synapse/unlabeled_20p.txt` | 16 |
| `eval` | `reproducibility/splits/synapse/eval.txt` | 4 |
| `test` | `reproducibility/splits/synapse/test.txt` | 6 |

## 4. AMOS SSNet_FP2_CT 5% CT-only 逐类结果

原始输出：`model/AMOS_SSNet_FP2_CT_5p_ct/VNet/evaluation_4metrics.txt`

| Class | DSC | HD95 | NSD | ASD |
|---|---:|---:|---:|---:|
| Spleen | 88.2 | 8.8 | 89.3 | 2.5 |
| Right Kidney | 85.5 | 8.9 | 89.3 | 4.6 |
| Left Kidney | 89.0 | 5.8 | 93.0 | 1.7 |
| Gallbladder | 7.0 | 119.0 | 7.0 | 119.0 |
| Esophagus | 0.0 | 128.0 | 0.0 | 128.0 |
| Liver | 90.2 | 11.0 | 87.0 | 3.0 |
| Stomach | 57.8 | 20.3 | 59.7 | 5.2 |
| Aorta | 81.4 | 10.3 | 84.9 | 2.7 |
| IVC | 67.3 | 8.1 | 76.4 | 2.1 |
| Pancreas | 55.7 | 12.2 | 64.6 | 3.9 |
| Right Adrenal | 0.0 | 128.0 | 0.0 | 128.0 |
| Left Adrenal | 35.4 | 12.6 | 58.5 | 7.5 |
| Duodenum | 45.6 | 16.2 | 56.3 | 5.7 |
| Bladder | 62.7 | 12.4 | 68.7 | 5.2 |
| Prostate/Uterus | 3.0 | 124.2 | 3.0 | 124.2 |
| **Mean** | **51.26** | **41.72** | **55.84** | **36.21** |

## 5. Synapse SSNet_FP2 20% 逐类结果

原始输出：`model/Synapse_SSNet_FP2_20p/unet/evaluation_4metrics.txt`

| Class | DSC | HD95 | NSD | ASD |
|---|---:|---:|---:|---:|
| Aorta | 79.7 | 64.8 | 71.2 | 20.9 |
| Gallbladder | 65.1 | 30.4 | 73.4 | 8.0 |
| Spleen | 64.2 | 63.6 | 66.5 | 21.1 |
| Left Kidney | 26.6 | 27.1 | 32.0 | 12.3 |
| Right Kidney | 62.5 | 5.3 | 79.8 | 1.4 |
| Liver | 88.8 | 69.3 | 77.0 | 17.0 |
| Stomach | 24.5 | 61.7 | 30.3 | 21.5 |
| Pancreas | 83.7 | 13.7 | 89.5 | 2.2 |
| Duodenum | 67.1 | 15.8 | 72.5 | 5.8 |
| Portal Vein | 44.6 | 15.3 | 59.6 | 5.0 |
| Vena Cava | 24.7 | 29.8 | 34.9 | 4.4 |
| Left Adrenal | 32.6 | 9.3 | 53.2 | 1.1 |
| Right Adrenal | 7.7 | 63.6 | 15.9 | 59.3 |
| **Mean** | **51.68** | **36.14** | **58.13** | **13.85** |

其余 baseline 的逐类结果见 `reproducibility/DETAILED_CLASS_RESULTS.md`。

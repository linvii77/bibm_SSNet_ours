# Detailed Per-Class Results

Last updated: 2026-07-02

All metrics are percentages or voxel-distance based values as produced by the local evaluation scripts. Column order is `DSC / ASD / HD95 / NSD`.

## AMOS SSNet_FP2_CT 5% CT-Only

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

## AMOS SSNet 5%

Source: `model/AMOS_SSNet_5p/VNet/evaluation_4metrics.txt`

| Class | DSC | ASD | HD95 | NSD |
|---|---:|---:|---:|---:|
| Spleen | 42.1 | 40.3 | 93.6 | 44.6 |
| Right Kidney | 45.7 | 32.3 | 70.8 | 48.3 |
| Left Kidney | 49.2 | 29.8 | 74.3 | 53.4 |
| Gallbladder | 6.7 | 119.5 | 119.5 | 6.7 |
| Esophagus | 0.0 | 128.0 | 128.0 | 0.0 |
| Liver | 80.6 | 9.4 | 34.6 | 74.0 |
| Stomach | 36.9 | 9.8 | 34.1 | 39.4 |
| Aorta | 58.8 | 6.6 | 21.1 | 61.2 |
| IVC | 27.3 | 13.9 | 32.1 | 35.2 |
| Pancreas | 36.3 | 7.8 | 23.4 | 42.7 |
| Right Adrenal | 0.0 | 128.0 | 128.0 | 0.0 |
| Left Adrenal | 0.0 | 128.0 | 128.0 | 0.0 |
| Duodenum | 9.1 | 15.1 | 29.9 | 20.5 |
| Bladder | 51.2 | 21.5 | 28.7 | 56.7 |
| Prostate/Uterus | 19.2 | 103.5 | 103.5 | 19.2 |
| **Mean** | **30.87** | **52.91** | **69.97** | **33.45** |

## Synapse SSNet_FP2 20%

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

## Synapse SSNet 20%

Source: `model/Synapse_SSNet_20p/unet/evaluation_4metrics.txt`

| Class | DSC | ASD | HD95 | NSD |
|---|---:|---:|---:|---:|
| Aorta | 70.0 | 13.3 | 42.0 | 70.9 |
| Gallbladder | 62.0 | 43.0 | 60.4 | 63.7 |
| Spleen | 59.5 | 24.3 | 43.9 | 69.4 |
| Left Kidney | 43.3 | 31.5 | 48.6 | 52.4 |
| Right Kidney | 44.7 | 2.4 | 7.0 | 64.8 |
| Liver | 87.0 | 19.1 | 77.6 | 69.7 |
| Stomach | 45.3 | 19.6 | 38.4 | 45.5 |
| Pancreas | 68.4 | 1.9 | 17.8 | 75.4 |
| Duodenum | 51.4 | 7.5 | 25.9 | 59.3 |
| Portal Vein | 41.3 | 4.2 | 36.3 | 48.5 |
| Vena Cava | 23.1 | 11.0 | 41.1 | 32.7 |
| Left Adrenal | 38.8 | 22.2 | 26.7 | 62.2 |
| Right Adrenal | 4.9 | 44.3 | 58.6 | 8.3 |
| **Mean** | **49.22** | **18.80** | **40.31** | **55.62** |

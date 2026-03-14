# PB-SAM: Self-Prompted Structural Refinement and Boundary-Modulated Task Interaction for Semantic Change Detection

This is the official PyTorch implementation of PB-SAM.

## Overview

PB-SAM decouples SAM as a **class-agnostic structural refiner**: the network first generates coarse change/boundary priors end-to-end as dense prompts to drive a SAM-inspired mask decoder for high-confidence structural masks, then uses these masks to soft-gate cross-temporal semantic interaction via SBTI, suppressing semantic bleeding and sharpening change boundaries.

<p align="center">
    <img src="Fig/PB-SAM.png" width="90%">
</p>

## Results

### Comparison with State-of-the-Art Methods

<p align="center">
    <img src="Fig/results_table.png" width="95%">
</p>

Results on the **SECOND** dataset:

| Method | OA (%) | mIoU (%) | SeK (%) | Fscd (%) |
|---|:---:|:---:|:---:|:---:|
| HRSCD-str.3 | 84.34 | 66.78 | 12.42 | 52.51 |
| HRSCD-str.4 | 86.65 | 71.34 | 18.91 | 58.33 |
| BITNet | 84.55 | 67.12 | 11.39 | 50.85 |
| BiSRNet | 87.68 | 73.10 | 23.16 | 63.32 |
| SCanNet | 87.39 | 72.99 | 23.42 | 63.66 |
| BT-SCD | 88.35 | 73.67 | 24.21 | 64.37 |
| MambaSCD | 86.48 | 73.41 | 22.83 | 55.72 |
| SCD-SAM | 86.82 | 70.22 | 17.33 | 58.40 |
| **PB-SAM (Ours)** | **88.75** | **74.57** | **25.14** | **65.19** |

Results on the **Landsat-SCD** dataset:

| Method | OA (%) | mIoU (%) | SeK (%) | Fscd (%) |
|---|:---:|:---:|:---:|:---:|
| HRSCD-str.3 | 90.05 | 77.86 | 30.04 | 71.12 |
| HRSCD-str.4 | 88.41 | 77.51 | 21.78 | 62.71 |
| BITNet | 87.89 | 71.92 | 20.26 | 64.93 |
| BiSRNet | 93.66 | 82.59 | 43.55 | 81.70 |
| SCanNet | 94.88 | 85.50 | 50.77 | 85.16 |
| BT-SCD | 96.15 | 88.74 | 59.32 | 88.56 |
| MambaSCD | 95.86 | 88.15 | 57.51 | 87.77 |
| SCD-SAM | 93.30 | 83.04 | 44.05 | 81.16 |
| **PB-SAM (Ours)** | **96.47** | **89.50** | **61.57** | **89.48** |

Results on the **JL1H** dataset:

| Method | OA (%) | mIoU (%) | SeK (%) | Fscd (%) |
|---|:---:|:---:|:---:|:---:|
| HRSCD-str.3 | 82.30 | 65.78 | 16.98 | 62.40 |
| HRSCD-str.4 | 83.10 | 67.91 | 19.54 | 64.10 |
| BITNet | 81.90 | 65.55 | 16.42 | 61.70 |
| BiSRNet | 82.37 | 68.49 | 21.62 | 64.86 |
| SCanNet | 83.29 | 68.93 | 23.21 | 66.80 |
| BT-SCD | 87.31 | 76.64 | 34.88 | 74.59 |
| MambaSCD | 87.20 | 75.19 | 32.85 | 74.30 |
| SCD-SAM | 82.90 | 68.21 | 20.45 | 64.04 |
| **PB-SAM (Ours)** | **87.91** | **77.03** | **35.02** | **75.12** |

## Requirements

- Python >= 3.8
- PyTorch >= 1.10.0
- CUDA >= 11.3

```bash
pip install -r requirements.txt
```

## Datasets

### SECOND Dataset

Download the SECOND dataset and organize it as follows:

```
PB-SAM/
├── datasets/
│   └── SECOND/
│       ├── train/
│       │   ├── im1/
│       │   ├── im2/
│       │   ├── label1/
│       │   └── label2/
│       └── val/
│           ├── im1/
│           ├── im2/
│           ├── label1/
│           └── label2/
```

## Pretrained Weights

Download `mobile_sam.pt` and place it under `./weights/`:

```
PB-SAM/
├── weights/
│   └── mobile_sam.pt
```

## Training

```bash
python train.py --batch-size 2 --epochs 100 --learning-rate 0.00035 --finetune True
```

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--backbone` | `msam_96` | Backbone type |
| `--batch-size` | `2` | Training batch size |
| `--epochs` | `100` | Number of training epochs |
| `--learning-rate` | `0.00035` | Learning rate |
| `--input-size` | `512` | Input image size |
| `--use-pb` | `True` | Enable PB-SAM modules |
| `--lambda-chg` | `1.0` | Weight for refined change loss |
| `--lambda-bd` | `1.0` | Weight for refined boundary loss |
| `--lambda-sbti` | `0.5` | Weight for SBTI loss |
| `--finetune` | `True` | Finetune with lower backbone LR |
| `--resume` | `""` | Checkpoint path or `"latest"` |

### Ablation Study

| Experiment | Configuration |
|---|---|
| Baseline (w/o PB-SAM) | `--use-pb False` |
| Full PB-SAM (w/o SBTI) | `--lambda-sbti 0` |
| Full PB-SAM | Default settings |

## Evaluation

Modify `pth_path` in `eval.py`, then run:

```bash
python eval.py
```

## Visualization

```bash
python visualization.py --pth_path <checkpoint_path>
```

## Architecture

The framework consists of three phases: **(A)** Siamese Semantic Branch with shared MobileSAM + CNN encoders, **(B)** E2E Self-Prompting + SAM Structural Refinement that generates coarse priors and refines them via a SAM mask decoder, and **(C)** SBTI + Compose that uses refined boundary to soft-gate cross-temporal semantic interaction.

Total loss: `L = L_seg + L_bn + L_sc + L_struct + λ_sbti * L_sbti`

## Project Structure

```
PB-SAM/
├── train.py                    # Training script
├── eval.py                     # Evaluation script
├── visualization.py            # Visualization script
├── main_model.py               # Main model (ChangeDetection)
├── models/
│   ├── pb_modules.py           # PB-SAM core modules
│   ├── Encoder/
│   │   ├── mobilesam.py        # MobileSAM TinyViT encoder
│   │   ├── moat.py             # MOAT CNN encoder
│   │   ├── DFI.py              # Dual-stream Feature Interaction
│   │   └── timm_compat.py      # timm compatibility
│   ├── Decoder/
│   │   ├── FPN.py              # Feature Pyramid Network
│   │   ├── AFPN_CARAFE.py      # Asymmetric FPN with CARAFE
│   │   └── CARAFE.py           # CARAFE upsampling
│   ├── head/
│   │   ├── FCN.py              # FCN classification head
│   │   └── CSD.py              # Cross-temporal attention (CotSR)
│   └── block/
│       ├── Base.py             # Base conv blocks & ChannelChecker
│       ├── Drop.py             # Dropout blocks
│       └── Field.py            # Field modules
├── datasets/
│   └── RS_ST.py                # SECOND dataset loader + boundary GT
├── utils/
│   ├── loss.py                 # Loss functions (incl. StructureRefineLoss, SBTILoss)
│   ├── utils.py                # Metrics (OA, mIoU, Sek, Fscd)
│   ├── common.py               # ScaleInOutput, CosOneCycle
│   ├── transform.py            # Data augmentation
│   ├── eval.py                 # Evaluation utilities
│   ├── eval_segm.py            # Segmentation evaluation
│   ├── crf.py                  # CRF post-processing
│   ├── data_vis.py             # Data visualization utilities
│   ├── load.py                 # Loading utilities
│   └── misc.py                 # Miscellaneous utilities
└── weights/
    └── mobile_sam.pt           # MobileSAM pretrained weights
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{pb-sam,
  title={PB-SAM: Self-Prompted Structural Refinement and Boundary-Modulated Task Interaction for Semantic Change Detection in Remote Sensing Images},
  author={},
  journal={},
  year={2025}
}
```

## Acknowledgements

This work builds upon [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) and [MOAT](https://github.com/google-research/deeplab2). We thank the authors for their excellent work.

# PB-SAM

**Prompt-Guided Structural Refinement for Semantic Change Mapping from Bi-Temporal Earth Observation Images**

This repository contains the official PyTorch implementation of **PB-SAM** for semantic change mapping from bi-temporal Earth observation images.

The repository follows the manuscript version prepared for *International Journal of Applied Earth Observation and Geoinformation*. The default code path uses the compact paper configuration, `--model-variant v5`, which keeps the final model at **20.51M parameters**, **151.36G FLOPs**, and **45.0 ms** inference time per 512 x 512 bi-temporal image pair on an RTX 4090.

## Motivation

Semantic change mapping often suffers from structural error propagation: coarse change localization can produce incomplete object structures, and uncertain boundaries can cause semantic bleeding during temporal interaction. PB-SAM addresses this problem by converting coarse change and boundary priors into dense prompts, refining them with a prompt-conditioned structural refiner, and using the refined boundary probability to modulate cross-temporal semantic interaction.

<p align="center">
  <img src="Fig/fig1_structural_error_propagation.png" width="95%">
</p>

## Framework

PB-SAM is designed around three components:

- **Continuous structural priors** generated from coarse change and boundary predictions.
- **Prompt-conditioned structural refinement** that turns dense prompts into refined change and boundary probabilities.
- **Soft Boundary-modulated Temporal Interaction (SBTI)** that suppresses cross-boundary semantic communication.

<p align="center">
  <img src="Fig/PB-SAM.png" width="90%">
</p>

## Main Results

The table reports the strongest competing baseline and PB-SAM on each dataset. Values are mean results over three independent runs.

| Dataset | Method | OA (%) | mIoU (%) | SeK (%) | Fscd (%) |
|---|---|---:|---:|---:|---:|
| SECOND | BT-SCD | 88.35 | 73.67 | 24.21 | 64.37 |
| SECOND | **PB-SAM** | **88.75** | **74.57** | **25.14** | **65.19** |
| Landsat-SCD | GSTM-SCD | 96.31 | 89.22 | 61.01 | 88.81 |
| Landsat-SCD | **PB-SAM** | **96.52** | **89.50** | **61.57** | **89.48** |
| JL1H | BT-SCD | 87.31 | 76.64 | 34.88 | 74.59 |
| JL1H | **PB-SAM** | **87.91** | **77.03** | **35.02** | **75.12** |

## Complexity

The paper configuration is `--model-variant v5`.

| Method | Params (M) | FLOPs (G) | Time (ms) |
|---|---:|---:|---:|
| HRSCD-str.3 | 10.42 | 28.46 | 14.0 |
| HRSCD-str.4 | 13.71 | 36.73 | 17.0 |
| BITNet | 3.55 | 4.35 | 7.0 |
| BiSRNet | 23.38 | 199.59 | 58.0 |
| SCanNet | 27.90 | 265.60 | 72.0 |
| BT-SCD | 24.91 | 213.44 | 61.0 |
| MambaSCD | 87.76 | 195.43 | 66.0 |
| SCD-SAM | 62.64 | 117.02 | 43.0 |
| VFM-ReSCD | 26.09 | 235.26 | 68.0 |
| GSTM-SCD | 52.77 | 113.81 | 39.0 |
| LGCANet | 31.02 | 56.58 | 27.0 |
| **PB-SAM** | **20.51** | **151.36** | **45.0** |

## Qualitative Examples

### SECOND

<p align="center">
  <img src="Fig/fig_qualitative_second.png" width="95%">
</p>

### Landsat-SCD

<p align="center">
  <img src="Fig/fig_qualitative_landsat.png" width="95%">
</p>

### JL1H

<p align="center">
  <img src="Fig/fig_qualitative_jl1h.png" width="95%">
</p>

### Transition Distribution and Failure Cases

<p align="center">
  <img src="Fig/fig_transition_matrix.png" width="80%">
</p>

<p align="center">
  <img src="Fig/fig_failure_cases.png" width="90%">
</p>

## Attribution Study

This ablation isolates whether the gain comes from generic refinement, the prompt-conditioned decoder, pretrained initialization, task-specific fine-tuning, or SBTI.

| Refiner | Pretrained | Tuned | SBTI | Params (M) | FLOPs (G) | mIoU (%) | SeK (%) | Fscd (%) |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| w/o Refiner | -- | -- | No | 18.25 | 121.5 | 70.9 | 18.6 | 59.4 |
| CNN Refiner | No | Yes | No | 19.05 | 130.0 | 72.8 | 20.6 | 61.3 |
| Random-init prompt decoder | No | Yes | No | 20.43 | 150.5 | 73.1 | 20.8 | 61.8 |
| Frozen pretrained decoder | Yes | No | No | 20.43 | 150.5 | 73.3 | 21.0 | 62.0 |
| Fine-tuned pretrained decoder | Yes | Yes | No | 20.43 | 150.5 | 73.6 | 21.4 | 62.2 |
| **PB-SAM** | **Yes** | **Yes** | **Yes** | **20.51** | **151.36** | **74.57** | **25.14** | **65.19** |

### Prompt and Hyperparameter Analysis

<p align="center">
  <img src="Fig/fig_prompt_ablation.png" width="70%">
</p>

<p align="center">
  <img src="Fig/fig_alpha_sensitivity.png" width="70%">
</p>

## Environment

```bash
conda create -n rscd python=3.8 -y
conda activate rscd
pip install -r requirements.txt
```

The code has been developed with PyTorch, CUDA, `timm`, `einops`, `opencv-python`, `scikit-image`, `matplotlib`, and `tensorboardX`.

## Pretrained Weights

Download the MobileSAM checkpoint and place it as:

```text
PB-SAM/
  weights/
    mobile_sam.pt
```

Large model checkpoints are not tracked in Git.

## Dataset Layout

The default loader expects the SECOND-style two-time semantic annotation format:

```text
PB-SAM/
  datasets/
    SECOND/
      train/
        im1/
        im2/
        label1/
        label2/
      val/
        im1/
        im2/
        label1/
        label2/
```

`label1` and `label2` are semantic maps for the two timestamps. The binary change mask and boundary target are generated online from these semantic labels.

## Training

Train the paper configuration on SECOND:

```bash
python train.py --model-variant v5 --batch-size 2 --epochs 100 --learning-rate 0.00035 --input-size 512 --lambda-chg 1.0 --lambda-bd 1.0 --lambda-sbti 0.5
```

Resume from the latest checkpoint:

```bash
python train.py --model-variant v5 --resume latest
```

Optional HRSCD-style training script:

```bash
python train_HRSCD.py --model-variant v5 --input-size 256 --num-classes 6
```

## Evaluation

```bash
python eval.py --model-variant v5 --pth_path checkpoints/SECOND/best.pth
```

## Visualization

```bash
python visualization.py --model-variant v5 --pth_path checkpoints/SECOND/best.pth --test_dir datasets/SECOND/val/ --pred_dir results/SECOND_visualization/
```

## Useful Ablation Commands

Disable PB-SAM modules:

```bash
python train.py --use-pb False
```

Train the compact model without SBTI:

```bash
python train.py --model-variant v5 --lambda-sbti 0
```

Run the original heavier configuration:

```bash
python train.py --model-variant v0
```

Optional student training with a V0 teacher:

```bash
python train.py --model-variant v6 --teacher-ckpt checkpoints/SECOND/pb_sam_v0_teacher.pth --distill-weight 0.2
```

## Repository Structure

```text
PB-SAM/
  train.py                  # SECOND training script
  train_HRSCD.py            # HRSCD-style training script
  eval.py                   # Evaluation script
  visualization.py          # Prediction visualization script
  main_model.py             # ChangeDetection model
  models/
    pb_modules.py           # Structural priors, dense prompts, structural refiner
    Encoder/                # MobileSAM/TinyViT and optional MOAT components
    Decoder/                # AFPN, FPN, lightweight FPN variants
    head/                   # Semantic and interaction heads
    block/                  # Shared convolutional blocks
  datasets/
    RS_ST.py                # SECOND-style dataset loader
    HRSCD.py                # HRSCD-style dataset loader
  utils/
    loss.py                 # Segmentation, structural, and SBTI losses
    utils.py                # Metrics
    common.py               # Scaling and learning-rate utilities
  Fig/                      # Paper figures used in this README
  weights/                  # Local pretrained weights, ignored by Git
```

## Citation

If this repository is useful for your research, please cite:

```bibtex
@misc{jia2026pbsam,
  title  = {Prompt-Guided Structural Refinement for Semantic Change Mapping from Bi-Temporal Earth Observation Images},
  author = {Jia, Xiangyu and Chen, Zhibo and Qin, Jushuang and Mu, Liping and Zhang, Shengyi and Zhang, Xinpeng and Ji, Shaoxiang},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## Acknowledgements

This work builds on ideas and implementations from MobileSAM and related semantic change detection models. We thank the authors for making their work publicly available.

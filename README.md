<div align="center">
<h1>National Park Change Detection</h1>
<h4>Finding New Buildings and Tree Removal from Before-and-After Satellite Images</h4>

<sub>Team 태양</sub>

<h3>🏆 1st Place (Grand Prize), Track 3<br/>2026 National Park Satellite Monitoring AI Challenge</h3>

[![Challenge](https://img.shields.io/badge/AIFactory-Challenge-1f6feb.svg)](https://aifactory.space/ko/competitions/9306)
[![Video](https://img.shields.io/badge/YouTube-1st_Place_Solution-ff0000.svg)](https://www.youtube.com/watch?v=D5Rg_QvVzro)
[![한국어](https://img.shields.io/badge/README-한국어-6b7280.svg)](README.ko.md)

</div>

<p align="center">
  <a href="https://www.youtube.com/watch?v=D5Rg_QvVzro"><img src="https://img.youtube.com/vi/D5Rg_QvVzro/maxresdefault.jpg" width="92%" alt="1st place solution video"></a>
  <br>
  <sub>Click to watch the 1st place solution video on the official AIFactory channel (in Korean)</sub>
</p>

## About

Given **two satellite images of the same place** (256×256 RGB, before and after), the system outputs **polygons of new buildings and tree removal**. It fuses six change detection models per class, then uses SAM3 to check and refine building candidates.

> This is a reimplementation based on our solution document, not the original submission code. Values missing from the document are estimated and marked `[추정]` in the source files. Weights and data are not included.

## 📊 Results

| | Score |
|---|---:|
| **Public** | **0.6858** |
| **Private rank** | **1st** |

These are the results of the original submission, not of this reimplementation. The score averages the two classes, each `0.5 × presence macro F1 + 0.5 × shape F-score (1 px tolerance)`. Higher is better.

## 💡 Key Idea

| Observation | Design choice |
|---|---|
| Validation on real changes from another country ranked models in the wrong order | **Match the domain**: validate on Korean satellite images with synthetic changes |
| Small changes are missed far more often than large ones | **Combine different backbones**: fuse CNN and DINOv2 features with 8-way TTA |
| Most roofs in the after image already existed before | **Separate proposal from verification**: SAM3 proposes roofs, a before/after classifier decides |
| Half of the tiles have no reliable tree removal label | **Mask the loss**: never treat a missing label as "no change" |

## 🧩 Architecture

<p align="center"><img src="assets/architecture.svg" width="100%" alt="Architecture"></p>

The CNN models share one encoder across both dates, exchange half of the channels between them, and fuse the two features with their absolute difference and product. m4 instead matches frozen DINOv2 features within a 3×3 neighborhood, which tolerates small misalignment.

## 🏋️ Training

<p align="center"><img src="assets/training.svg" width="100%" alt="Training stages"></p>

The candidate classifier on top of frozen SAM3 features also learns the **direction of time**. Same-date pairs and reversed positives are used as negatives, so demolition and appearance changes are not reported as new buildings.

```
L = BCE(forward, label) + 0.5 · BCE(same date, 0) + 0.5 · BCE(reversed positive, 0)
```

## 🔍 Findings

Measured during the original development.

**Validation domain matters more than real labels.** We found no real new building or tree removal in 13,612 Korean national park image pairs, so we built a validation set from unchanged pairs and synthetic changes.

| Validation set | Rank correlation with leaderboard (Spearman) |
|---|---:|
| Real changes, New Zealand | -0.40 |
| **Korean images + synthetic changes (v4)** | **+0.75** |

**Detecting small changes is the bottleneck.**

| New building area (px²) | 20–50 | 50–100 | 100–300 | 300–1000 | 1000+ |
|---|---:|---:|---:|---:|---:|
| Detection rate | 0.16 | 0.21 | 0.46 | 0.68 | 0.87 |

**Agreement between two classifiers adds detections without adding false positives.** The new classifier alone scores higher on Korean data, but raises false positives in both regions.

| Building candidates | Korea, 124 pairs | TP / FP | France, 421 pairs | TP / FP |
|---|---:|---:|---:|---:|
| Existing pipeline | 0.6652 | 31 / 21 | 0.8914 | 300 / 16 |
| New classifier alone | 0.6883 | 34 / 25 | 0.8885 | 301 / 21 |
| **Both agree (final)** | **0.6820** | **32 / 21** | **0.8966** | **301 / 16** |

## 🛠️ Setup

```bash
pip install -r requirements.txt
python scripts/score.py --selftest
```

Datasets must be obtained separately under their own terms.

| Dataset | Region | Note |
|---|---|---|
| LINZ, ValaisCD, b-FLAIR | New Zealand, Switzerland, France | Public |
| AI Hub 491, 71363 | Korea | No redistribution, and export outside Korea needs a separate agreement |

Our synthetic Korean data is derived from AI Hub 71363, so it is not released.

## 🚀 Quick Start

```bash
export NPS_TIMM_DIR=/path/to/timm   # contains <timm tag>/model.safetensors

# Stage 1
for m in m0 m1 m3 m4; do
  python src/train.py --preset $m --pretrained --device cuda:0 --out experiments/$m
done

# Stage 2
python src/train.py --preset m2 --init experiments/m1/best.pt --device cuda:0 --out experiments/m2
python src/train.py --preset m5 --init experiments/m0/best.pt --device cuda:0 --out experiments/m5

# Score the six-model ensemble
python scripts/eval_ensemble.py --runs experiments --out experiments/ensemble --tta
```

Use `--hours` to set a time budget and `--resume` to continue an interrupted run.

<details>
<summary><b>Repository structure</b></summary>

```
├── src/          # Data, models, losses, training, post-processing, SAM3 roof correction
├── scripts/      # Scorer, ensemble evaluation, data preparation
├── deploy/       # Run training on a rented GPU server
└── assets/       # Figures
```

</details>

<details>
<summary><b>What is included</b></summary>

| Component | Status |
|---|---|
| Scorer, data loading, six models, losses, training, ensemble evaluation | Included |
| SAM3 roof correction | Code only, not tested end to end |
| Training of the ROI classifier, roof network, and SAM3 feature classifier | Not included |
| Synthetic data generator, final inference notebook | Not included |

</details>

## 🔭 Limitations and Future Work

- **Real Korean labels are scarce**: training relies on synthetic changes and data from other countries.
- **Inference is expensive**: six models, 8-way TTA, and staged verification. Distillation and selective candidate processing could reduce the cost.

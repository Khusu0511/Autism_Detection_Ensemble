# 🧠 Autism Spectrum Disorder Detection — Heterogeneous CNN Ensemble

> Binary classification of facial images into **Autistic** and **Non-Autistic** categories using an ensemble of four CNN backbones with CBAM + SE attention, Optuna CMA-ES weight optimization, and Test-Time Augmentation.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Results](#results)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [How to Run](#how-to-run)
- [Outputs](#outputs)
- [Explainability](#explainability)
- [Contact](#contact)

---

## Overview

This project implements an automated ASD screening system that analyzes facial images. The core idea is that no single CNN architecture captures the full spectrum of facial phenotypic cues associated with ASD — so instead of relying on one model, we combine four architecturally diverse backbones into a weighted ensemble, where each model contributes complementary feature representations.

**Key components:**

- **Four CNN backbones**: MobileNetV2, InceptionV3, EfficientNetB3, ResNet50V2 — each pretrained on ImageNet and fine-tuned on the ASD dataset
- **Attention heads**: Every backbone is augmented with a CBAM (channel + spatial attention) and Squeeze-and-Excitation (SE) block before the classification layers
- **Three-phase fine-tuning**: Head-only → partial unfreeze (top 50%) → full unfreeze, with cosine-annealed learning rates
- **Optuna CMA-ES fusion**: Ensemble weights are not uniform — they are automatically optimized over 120 trials on the validation set
- **12-step TTA**: Test-Time Augmentation averages 12 stochastic forward passes per image to reduce prediction variance
- **Explainability**: Grad-CAM heatmaps and LIME superpixel maps for all four backbones

---

## Results

All metrics evaluated on the 300-image held-out test set with 12-step TTA applied.

| Model             | Accuracy | Precision | Recall  | F1 Score | AUC-ROC |
|-------------------|----------|-----------|---------|----------|---------|
| MobileNetV2       | 87.33%   | 87.33%    | 87.33%  | 87.33%   | 0.9478  |
| InceptionV3       | 90.33%   | 90.33%    | 90.33%  | 90.32%   | 0.9618  |
| EfficientNetB3    | 90.67%   | 90.67%    | 90.67%  | 90.65%   | 0.9640  |
| ResNet50V2        | 91.33%   | 91.33%    | 91.33%  | 91.33%   | 0.9692  |
| **Proposed Ensemble** | **92.33%** | **92.43%** | **92.33%** | **92.33%** | **0.9702** |

**Optimized CMA-ES Ensemble Weights:**

| Model          | Weight |
|----------------|--------|
| MobileNetV2    | 0.1633 |
| InceptionV3    | 0.4954 |
| EfficientNetB3 | 0.2722 |
| ResNet50V2     | 0.0691 |

---

## Architecture

### Backbone Selection

Each backbone is chosen from a different CNN family to maximize representational diversity:

| Backbone       | Parameters | Design Principle                                      |
|----------------|-----------|-------------------------------------------------------|
| MobileNetV2    | 3.4M       | Depthwise separable convolutions; low-level textures  |
| InceptionV3    | 23.9M      | Multi-scale parallel convolutions                     |
| EfficientNetB3 | 12.3M      | Compound scaling (depth × width × resolution)         |
| ResNet50V2     | 25.6M      | Pre-activation residual learning                      |

### Classification Head (per backbone)

```
Backbone output
    → CBAM Channel Attention  (shared MLP, reduction ratio 8)
    → CBAM Spatial Attention  (7×7 conv + sigmoid)
    → Global Average Pooling
    → SE Block                (FC → ReLU → FC → sigmoid, ratio 16)
    → Dense(512, ReLU) + BatchNorm + Dropout(0.50)
    → Dense(256, ReLU) + Dropout(0.35)
    → Dense(2) → Softmax (float32 cast for stability)
```

### Three-Phase Fine-Tuning

| Phase | Epochs | Learning Rate | Backbone Layers |
|-------|--------|---------------|-----------------|
| 1     | 20     | 3e-4          | All frozen       |
| 2     | 60     | 4e-5          | Top 50% unfrozen |
| 3     | 20     | 5e-6          | All unfrozen     |

- BatchNorm layers remain **frozen in all phases**
- Cosine annealing with 5-epoch linear warm-up (Phases 2 & 3)
- Label smoothing: ε = 0.08
- Optimizer: AdamW (weight decay λ = 1e-4)
- Early stopping: patience = 15

### Ensemble Fusion Objective (Optuna CMA-ES)

```
L(w) = 0.5 × Accuracy + 0.3 × F1 + 0.2 × AUC-ROC
```

Optimized over 120 trials on the validation set using the CMA-ES sampler.

---

## Dataset

**Autism Facial Image Dataset** — sourced from Kaggle.

| Split      | Autistic | Non-Autistic | Total |
|------------|----------|--------------|-------|
| Train      | 1,193    | 1,193        | 2,386 |
| Validation | 127      | 127          | 254   |
| Test       | 150      | 150          | 300   |
| **Total**  | **1,470**| **1,470**    | **2,940** |

- Perfectly balanced (50:50) across all splits — no class weighting required
- Images resized to 224×224 RGB
- No face alignment or background subtraction applied

**Training augmentations applied:**
- Random horizontal flip
- Random zoom (factor 0.10), translation (factor 0.10)
- Random hue jitter (±0.05), brightness (±0.15), contrast (0.8–1.2)
- CutOut: one 32×32 patch masked per image
- Mixup: convex combination of image pairs (α = 0.25)

To use your own dataset, update the path keys in `CONFIG` (see [Configuration](#configuration)):
```python
CONFIG['train_dir'] = '/path/to/your/train'
CONFIG['valid_dir'] = '/path/to/your/valid'
CONFIG['test_dir']  = '/path/to/your/test'
```
Expected folder structure:
```
dataset/
├── train/
│   ├── Autistic/
│   └── Non_Autistic/
├── valid/
│   ├── Autistic/
│   └── Non_Autistic/
└── test/
    ├── Autistic/
    └── Non_Autistic/
```

---

## Installation

### Requirements

- Python ≥ 3.9
- TensorFlow ≥ 2.12 (GPU recommended)
- CUDA-compatible GPU (tested on Kaggle P100/T4)

### Install dependencies

```bash
pip install tensorflow optuna cmaes lime scikit-learn \
            matplotlib seaborn opencv-python Pillow tqdm
```

Or all at once (as used in the notebook):

```bash
pip install -q tensorflow optuna cmaes lime scikit-learn matplotlib seaborn opencv-python Pillow tqdm
```

---

## Project Structure

```
Autism_Detection_Ensemble/
│
├── Autism_Detection_Code.ipynb     # Main notebook (end-to-end pipeline)
│
├── checkpoints/                    # Saved model weights (per phase)
│   ├── MobileNetV2_p1_best.keras
│   ├── MobileNetV2_p2_best.keras
│   ├── MobileNetV2_p3_best.keras
│   ├── ... (same for all 4 backbones)
│   ├── mobilenetv2.keras           # Final saved model
│   ├── inceptionv3.keras
│   ├── efficientnetb3.keras
│   └── resnet50v2.keras
│
└── results/                        # All evaluation outputs
    ├── best_weights.json           # Optimized CMA-ES ensemble weights
    ├── config.json                 # Full CONFIG snapshot
    ├── training_times.json         # Per-model training duration
    ├── performance_summary.csv     # Accuracy / F1 / AUC table
    ├── training_curves.png         # Loss & accuracy curves (all phases)
    ├── confusion_matrices.png      # Confusion matrices (all models)
    ├── roc_curves.png              # ROC curves (all models)
    ├── accuracy_vs_speed.png       # Bar chart: accuracy & training time
    ├── lime_mobilenet.png          # LIME explanations — MobileNetV2
    ├── lime_effnet.png             # LIME explanations — EfficientNetB3
    └── gradcam_mobilenetv2.png     # Grad-CAM heatmaps — MobileNetV2
```

---

## Configuration

All hyperparameters are controlled from a single `CONFIG` dictionary at the top of the notebook:

```python
CONFIG = {
    # Paths
    'data_dir':    '/kaggle/input/.../AutismDataset',
    'train_dir':   '.../AutismDataset/train',
    'valid_dir':   '.../AutismDataset/valid',
    'test_dir':    '.../AutismDataset/test',

    # Data
    'classes':     ['Autistic', 'Non_Autistic'],
    'num_classes': 2,
    'img_size':    (224, 224),
    'batch_size':  32,

    # Training phases
    'phase1_epochs': 20,   'phase1_lr': 3e-4,
    'phase2_epochs': 60,   'phase2_lr': 4e-5,
    'phase3_epochs': 20,   'phase3_lr': 5e-6,
    'warmup_epochs': 5,
    'patience':      15,

    # Regularization
    'label_smoothing': 0.08,
    'mixup_alpha':     0.25,
    'cutout_size':     32,

    # Ensemble optimization
    'optuna_trials': 120,

    # Inference
    'tta_steps': 12,

    # Output
    'checkpoint_dir': '/kaggle/working/checkpoints',
    'results_dir':    '/kaggle/working/results',
}
```

---

## How to Run

The notebook is self-contained and executes the full pipeline sequentially. Run all cells top to bottom.

### Step-by-step execution order

| Step | Notebook Section | Description |
|------|-----------------|-------------|
| 1 | Install dependencies | Installs all required packages |
| 2 | Imports | Loads libraries, sets seeds, configures GPU memory growth |
| 3 | Configuration | Defines all hyperparameters in `CONFIG` |
| 4 | Data Pipeline | Builds `tf.data` pipelines with augmentation for all 4 backbones |
| 5 | Model Builders | Constructs CBAM + SE attention heads on top of each backbone |
| 6 | Unfreeze Strategy | Defines cosine LR schedule and phase-wise unfreeze helpers |
| 7 | Three-Phase Training | Trains each backbone independently (MobileNetV2 → InceptionV3 → EfficientNetB3 → ResNet50V2) |
| 8 | Cache Val Predictions | Runs each model on the validation set and stores softmax outputs |
| 9 | Optuna CMA-ES | Optimizes ensemble weights over 120 trials |
| 10 | TTA Inference | Runs 12-step TTA on the test set for all models |
| 11 | Hybrid Ensemble | Fuses TTA predictions using optimized weights; computes final metrics |
| 12 | Confusion Matrices + ROC | Generates and saves evaluation plots |
| 13 | XAI — LIME | LIME superpixel explanations for MobileNetV2 and EfficientNetB3 |
| 14 | XAI — Grad-CAM | Grad-CAM heatmaps overlaid on test images |
| 15 | Single Image Inference | Runs the full ensemble on any single image path |
| 16 | Final Report | Prints summary of architecture, weights, and metrics |
| 17 | Save Models | Saves all four `.keras` model files and JSON outputs |

### Single image inference (after training)

```python
result = predict_image('/path/to/face_image.jpg')
# Returns: {'label': 'Autistic', 'confidence': 0.9187,
#            'probabilities': {'Autistic': 0.9187, 'Non_Autistic': 0.0813}}
```

### Loading saved models (inference only)

```python
import tensorflow as tf
import json

model_mobile    = tf.keras.models.load_model('checkpoints/mobilenetv2.keras')
model_inception = tf.keras.models.load_model('checkpoints/inceptionv3.keras')
model_effnet    = tf.keras.models.load_model('checkpoints/efficientnetb3.keras')
model_resnet    = tf.keras.models.load_model('checkpoints/resnet50v2.keras')

with open('results/best_weights.json') as f:
    weights = json.load(f)
```

---

## Outputs

After a full run, the `results/` directory will contain:

| File | Description |
|------|-------------|
| `best_weights.json` | CMA-ES optimized weights for each backbone |
| `performance_summary.csv` | Accuracy, F1, AUC-ROC for all models |
| `training_curves.png` | Train/val accuracy and loss curves across all three phases |
| `confusion_matrices.png` | Per-model confusion matrices on the test set |
| `roc_curves.png` | ROC curves for all models and the ensemble |
| `accuracy_vs_speed.png` | Comparative bar charts of accuracy and training time |
| `lime_*.png` | LIME superpixel attribution maps |
| `gradcam_*.png` | Grad-CAM heatmaps and overlays |
| `config.json` | Full configuration snapshot for reproducibility |
| `training_times.json` | Phase-level training durations per model |

---

## Explainability

The pipeline provides two complementary explanation methods:

**Grad-CAM** — Computes gradient-weighted class activation maps from the final convolutional layer of each backbone. Target layers:

| Model              | Target Layer |
|--------------------|-------------|
| MobileNetV2        | `Conv_1`    |
| InceptionV3        | `mixed10`   |
| EfficientNetB3     | `top_conv`  |
| ResNet50V2         | `post_bn`   |

**LIME** — Partitions each image into superpixels, masks random subsets, and fits a sparse linear model to the ensemble's outputs on these perturbations. Green regions = positive contributors; red regions = non-contributors (background, hair).

Both methods consistently highlight the **periocular region, nasal bridge, and perioral area** for Autistic samples — consistent with established craniofacial morphometric findings in the ASD literature.

---

## Contact

The source code for this project is hosted in a **private GitHub repository**:
[https://github.com/Khusu0511/Autism_Detection_Ensemble](https://github.com/Khusu0511/Autism_Detection_Ensemble)

To request access, please contact the author directly via GitHub.

---

*This project is intended for research purposes only and is not a substitute for professional clinical diagnosis.*

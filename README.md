# Self-Supervised Learning — SimCLR vs BYOL

> Built from scratch. No pretrained weights. No labels during training.  
> Just augmentations, a loss function, and 100 epochs.

**Author:** Youssef Dihaji  
**Framework:** PyTorch  
**Dataset:** CIFAR-10 (60,000 images, 32×32, 10 classes)  
**Hardware:** Kaggle GPU T4 x2 / Google Colab T4

---

## What is This?

This project implements and compares two self-supervised learning pipelines completely from scratch:

- **SimCLR** — contrastive learning using NT-Xent loss
- **BYOL** — Bootstrap Your Own Latent, no negative pairs needed

Both models are evaluated using **linear evaluation**: freeze the encoder, train a single linear layer on top with labels. A good encoder should make the 10 CIFAR-10 classes linearly separable — no fine-tuning needed.

---

![Linear-evaluation accuracy for SimCLR and BYOL](assets/linear-evaluation.svg)

## Results

| Metric | SimCLR | BYOL |
|---|---|---|
| Contrastive accuracy | 83.8% | 88.0% |
| **Linear eval (test accuracy)** | **83.01%** | **76.97%** |
| Total parameters | 11.5M | 23.1M |
| Needs negative pairs | Yes | No |
| Batch size sensitive | Very | Less |

### Baselines

| Method | Accuracy |
|---|---|
| Random guess (10 classes) | 10.00% |
| BYOL — ours | 76.97% |
| SimCLR — ours | 83.01% |
| Fully supervised ResNet-18 | ~93.00% |

---

## Project Structure

```
Self-Supervised-Learning/
│
├── data/
│   └── augmentations.py          # augmentation pipeline
│
├── models/
│   ├── resnet.py                 # modified ResNet-18 encoder
│   ├── projection_head.py        # shared MLP component
│   ├── predictor.py              # BYOL predictor (online only)
│   ├── simclr.py                 # full SimCLR model
│   └── byol.py                   # full BYOL model
│
├── losses/
│   ├── nt_xent.py                # SimCLR contrastive loss
│   └── byol_loss.py              # BYOL regression loss
│
├── Notebooks/
│   ├── 01-Setup.ipynb
│   ├── 02-Augmentation.ipynb
│   ├── 03-Encoder.ipynb
│   ├── 04-NTXent-Loss.ipynb
│   ├── 05-SimCLR.ipynb
│   ├── 06-Train-SimCLR.ipynb
│   └── 07-BYOL.ipynb
│
├── train_simclr.py
├── train_byol.py       # placeholder; use BYOL notebook
├── linear_eval.py      # placeholder; use experiment notebooks
└── requirements.txt
```

---

## How It Works

### Augmentation Pipeline

Each image is augmented twice independently to produce two views. The model learns that two different-looking crops of the same image should have similar representations.

| Transform | Purpose |
|---|---|
| Random resized crop (scale 0.2–1.0) | Location invariance |
| Random horizontal flip (p=0.5) | Orientation invariance |
| Color jitter | Color invariance |
| Random grayscale (p=0.2) | Color channel invariance |
| Gaussian blur (p=0.5) | Texture invariance |

### Encoder

Both models use a modified ResNet-18 adapted for CIFAR-10's 32×32 images:
- First conv: 7×7 → 3×3, stride 2 → 1 (preserves spatial resolution)
- Max pooling removed (prevents crushing small images)
- Classification head removed (we only want the feature extractor)

Output: a 512-dimensional representation vector per image.

### SimCLR

```
view1 → encoder → projector → z1 ──┐
                                     ├── NT-Xent Loss
view2 → encoder → projector → z2 ──┘
```

The NT-Xent loss asks: *which of the other 2N−1 vectors in the batch is my positive partner?*  
Temperature τ = 0.5 · Batch size = 256 · 510 negatives per anchor.

### BYOL

```
Online:  view1 → encoder → projector → predictor → q
Target:  view2 → encoder → projector → z  (EMA, no gradients)

Loss = 2 − 2 · cosine_similarity(normalize(q), normalize(z))
```

The target network is never updated by gradients — it tracks the online network via exponential moving average (momentum = 0.996). This asymmetry prevents representation collapse without needing negative pairs.

---

## Quickstart

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train SimCLR

```bash
python train_simclr.py
```

The script exists, but the full training environment and execution have not been verified in this documentation review.

### Explore/train BYOL

**Current status:** `train_byol.py` contains only `# placeholder` and is not a runnable trainer. Open the BYOL notebook in `Notebooks/` to inspect the implementation; a standalone reproducible training script still needs to be added.

### Linear evaluation

**Current status:** `linear_eval.py` contains only `# placeholder` and is not runnable. Review the evaluation results documented in this repository; reproducing them requires completing an executable evaluation script or notebook workflow.

---

## Requirements

See `requirements.txt`. Main dependencies:

- Python 3.10+
- PyTorch 2.0+
- torchvision
- numpy
- matplotlib
- scikit-learn (for linear evaluation and t-SNE)

---

## Key Takeaways

**Self-supervised learning works.** SimCLR reached 83% on CIFAR-10 with zero labels during training — 73 percentage points above random chance.

**The augmentation strategy defines what the model learns.** The encoder learns to be invariant to whatever augmentations are applied. The choice of augmentations directly shapes the representation space.

**Contrastive accuracy ≠ representation quality.** BYOL scored higher on its own pretraining metric (88% vs 83.8%) but lower on linear eval (76.97% vs 83.01%).

**Negatives matter at small scale.** SimCLR's 510 negatives per step create a harder, more informative task at 100 epochs. BYOL's gentler learning signal needs more time and a larger encoder to fully shine.

---

## What's Next

- Train both models for 300+ epochs
- Swap ResNet-18 for ResNet-50
- Try DINO — combines BYOL's architecture with self-distillation
- Experiment with different augmentation strategies
- Compare linear evaluation vs full fine-tuning

---

*No pretrained weights. No labels during training. Just augmentations and a loss function.*

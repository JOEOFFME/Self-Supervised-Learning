# Self-Supervised Learning — Final Project Report

> **Author:** Youssef Dihaji
> **Framework:** PyTorch
> **Dataset:** CIFAR-10 (60,000 images, 32×32, 10 classes)
> **Hardware:** Kaggle GPU T4 x2 / Google Colab T4

---

## What is Self-Supervised Learning?

Self-supervised learning trains a model to learn useful representations
without any human labels. Instead of telling the model "this is a cat",
we define a task from the data structure itself.

In our case the task is simple: two different augmented views of the same
image should produce similar representations. That single constraint,
applied across thousands of images, is enough to teach the encoder
the visual structure of the world.

The result is an encoder that organizes images in a high-dimensional space
so that semantically similar images end up close together —
purely from unlabeled data.

---

## Project Goal

Build two self-supervised learning pipelines completely from scratch
and compare their learned representations:

- **SimCLR** — contrastive learning with NT-Xent loss
- **BYOL** — bootstrap your own latent, no negatives needed

Evaluate both using **linear evaluation**: freeze the encoder,
train a single linear layer on top with labels, measure accuracy.
A good encoder should make the classes linearly separable —
straight lines in the representation space should be enough to classify.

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
├── checkpoints/
│   ├── simclr_final.pt           # trained SimCLR encoder
│   └── byol_final.pt             # trained BYOL encoder
│
├── logs/
│   ├── augmentation_preview.png
│   ├── similarity_matrix.png
│   ├── simclr_metrics.png
│   ├── byol_metrics.png
│   ├── byol_linear_eval.png
│   └── tsne_comparison.png
│
├── train_simclr.py
├── train_byol.py
└── linear_eval.py
```

---

## Notebooks

| Notebook | Description | Status |
|---|---|---|
| 01-Setup.ipynb | Project structure, Drive setup | ✅ |
| 02-Augmentations.ipynb | Augmentation pipeline + visualization | ✅ |
| 03-Encoder.ipynb | ResNet encoder + projection head | ✅ |
| 04-NTXent-Loss.ipynb | NT-Xent loss + experiments | ✅ |
| 05-SimCLR.ipynb | Full SimCLR model + training + eval | ✅ |
| 06-BYOL.ipynb | BYOL model + training + eval | ✅ |
| 07-Comparison.ipynb | t-SNE + final comparison | ✅ |

---

## Step 1 — Augmentation Pipeline

The augmentation pipeline is the foundation of both methods.
Each image is augmented twice independently to produce two views.
The two views look different but come from the same image —
that's the self-supervised signal.

**Transforms applied:**

| Transform | Parameters | Purpose |
|---|---|---|
| Random resized crop | scale 0.2–1.0 | Location invariance |
| Random horizontal flip | p=0.5 | Orientation invariance |
| Color jitter | brightness, contrast, saturation, hue | Color invariance |
| Random grayscale | p=0.2 | Color channel invariance |
| Gaussian blur | kernel=3, p=0.5 | Texture invariance |
| Normalize | CIFAR-10 mean/std | Stable training |

The augmentations are applied live during training — every epoch
the model sees a different pair of views for every image.
This prevents memorization and forces the encoder to learn
invariances rather than specific augmented versions.

---

## Step 2 — Encoder Architecture

Both SimCLR and BYOL use the same encoder: a modified ResNet-18.

**Standard ResNet-18 was designed for 224×224 ImageNet images.
Two modifications were made for CIFAR-10's 32×32 images:**

- First conv: kernel 7×7 → 3×3, stride 2 → 1
  (preserves spatial resolution on small images)
- Max pooling removed
  (prevents crushing the image before learning starts)
- Final classification head removed
  (we only want the feature extractor, not a classifier)

```
Input  : (N, 3, 32, 32)
Output : (N, 512)           ← representation vector y
Params : 11,168,832
```

**Projection Head** — small MLP on top of the encoder.
Maps 512-dim representations to 128-dim space where the loss operates.
Discarded after training — only the encoder is kept.

```
Architecture : Linear(512→512) → BatchNorm → ReLU → Linear(512→128)
Input  : (N, 512)
Output : (N, 128)           ← projection vector z
Params : 329,344
```

---

## SimCLR

### Concept

For each image, create two augmented views.
Train the encoder so that views from the same image produce
similar representations, and views from different images
produce dissimilar representations.

No labels. No explicit supervision.
The only signal is the structure of the augmentations.

### Architecture

```
view1 → encoder → y1 (512) → projector → z1 (128) ──┐
                                                       ├── NT-Xent Loss
view2 → encoder → y2 (512) → projector → z2 (128) ──┘

Single shared network. Both views use the same weights.
Total parameters: 11,498,176
```

### NT-Xent Loss

Normalized Temperature-scaled Cross Entropy Loss.

For a batch of N images with 2N views total, for each anchor:
*which of the other 2N−1 vectors is my positive partner?*

```
ℓ(i,j) = −log [ exp(sim(zᵢ,zⱼ)/τ) / Σₖ≠ᵢ exp(sim(zᵢ,zₖ)/τ) ]

Full batch loss: L = (1/2N) · Σ [ℓ(i,j) + ℓ(j,i)]
```

The loss is low when the positive pair scores higher than all negatives.
The loss is high when negatives dominate.

**Temperature effect (τ):**

| τ | Loss (identical vectors) | Behavior |
|---|---|---|
| 0.07 | 0.0000 | Very sharp — forces precise discrimination |
| 0.10 | 0.0010 | Sharp |
| 0.20 | 0.1075 | Moderate |
| 0.50 | 1.0778 | Soft |
| 1.00 | 1.8021 | Flat — weak gradient signal |

**Batch size effect:**

| N | Loss (random vectors) | Negatives per anchor |
|---|---|---|
| 8 | 2.68 | 14 |
| 32 | 4.17 | 62 |
| 128 | 5.55 | 254 |
| 256 | 6.24 | 510 |

Larger batch = more negatives = harder task = richer gradient signal.
This is why the original SimCLR paper used batch size 4096.

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 100 |
| Batch size | 256 |
| Learning rate | 3e-4 |
| LR schedule | Cosine annealing |
| Temperature τ | 0.5 |
| Optimizer | Adam (weight decay 1e-4) |
| Training time | ~2.5 hours |

### SimCLR Training Results

| Epoch | Loss | Contrastive Accuracy |
|---|---|---|
| 1 | 5.26 | 0.200 |
| 25 | 4.80 | 0.640 |
| 50 | 4.72 | 0.760 |
| 75 | 4.61 | 0.810 |
| 100 | 4.54 | 0.838 |

Loss decreased steadily from 5.3 → 4.55
Contrastive accuracy rose from 20% → 83.8%

---

## BYOL

### Concept

Bootstrap Your Own Latent — no negative pairs at all.

Two networks: an online network that learns by gradient descent,
and a target network that slowly tracks it via exponential moving average.
The online network tries to predict what the target network would output
for a different view of the same image.

### Why It Doesn't Collapse

Without negatives, a naive approach would collapse —
both networks would output a constant and the loss would be zero.
BYOL avoids this through two mechanisms:

**Asymmetry** — only the online network has a predictor MLP.
The target network stops at the projection head.
This breaks the symmetry and prevents the trivial constant solution.

**EMA target** — the target network is never updated by gradients.
It's always a smoothed historical version of the online network.
The online network is always chasing a moving target —
collapse never becomes the easy solution.

### Architecture

```
Online network:  encoder → projector → predictor → q
Target network:  encoder → projector → z  (no predictor, no gradients)

Direction 1: online(view1) → q1  vs  target(view2) → z2  → MSE loss
Direction 2: online(view2) → q2  vs  target(view1) → z1  → MSE loss

Both directions computed. Gradients only through online path.
```

**Parameter count:**

| Component | Parameters |
|---|---|
| Online encoder | 11,168,832 |
| Online projector | 329,344 |
| Predictor | 132,736 |
| Target encoder | 11,168,832 |
| Target projector | 329,344 |
| **Total** | **23,129,088** |

### BYOL Loss

```
loss(q, z) = 2 − 2 · (normalize(q) · normalize(z))

Symmetric: L = loss(q1, z2) + loss(q2, z1)
Range: [0, 4]
```

Loss = 0 when prediction matches target exactly.
Loss = 4 when they point in opposite directions.
No temperature. No negatives. No softmax.

### EMA Update

```
θ_target ← m · θ_target + (1 − m) · θ_online
```

Momentum m starts at 0.996 and increases gradually toward 1.0.
The target network becomes increasingly stable as training progresses.
Change magnitude per step: ~0.0000012 — extremely slow and stable.

### Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 100 |
| Batch size | 256 |
| Learning rate | 3e-4 |
| LR schedule | Cosine annealing |
| Base momentum | 0.996 |
| Optimizer | Adam (weight decay 1e-4) |
| Training time | ~2.5 hours |

### BYOL Training Results

| Epoch | Loss | Contrastive Accuracy |
|---|---|---|
| 1 | 1.33 | 0.036 |
| 25 | 0.52 | 0.580 |
| 50 | 0.47 | 0.760 |
| 75 | 0.44 | 0.840 |
| 100 | 0.42 | 0.880 |

Loss dropped sharply from 1.33 → 0.42 in the first 20 epochs,
then settled into a smooth gradual descent.
Contrastive accuracy rose from 3.6% → 88.0%.

---

## Linear Evaluation

### What It Is

After pretraining the encoder is completely frozen — not a single
gradient touches it. A single linear layer is trained on top
using labeled CIFAR-10.

This tests whether the representations are linearly separable.
If the encoder organized the embedding space well,
straight hyperplanes should be enough to classify most images correctly.

### Why This Matters

A linear layer can only draw straight lines through the space.
It has no ability to twist or reshape the representations.
If it achieves high accuracy, the structure was already there —
put there by the self-supervised pretraining alone.

### SimCLR Linear Evaluation

| Metric | Value |
|---|---|
| **Final test accuracy** | **83.01%** |
| Final train accuracy | 82.52% |
| Epoch 1 accuracy | ~78% |

The jump to 78% at epoch 1 is the clearest proof of success —
before the linear layer had barely learned anything,
the representations were already nearly separable.

### BYOL Linear Evaluation

| Metric | Value |
|---|---|
| **Final test accuracy** | **76.97%** |
| Final train accuracy | ~76.5% |
| Epoch 1 accuracy | ~68% |

---

## t-SNE Visualization

t-SNE compresses the 512-dimensional representation space down to 2
dimensions so we can visualize it. Each dot is one of the 10,000
CIFAR-10 test images. Colors represent the 10 classes.

**Neither model ever saw a single label during pretraining.**

### SimCLR t-SNE

10 clearly separated clusters with visible boundaries between classes.
Notable observations:

- Automobile and truck cluster near each other — both are vehicles
- Dog and cat cluster near each other — both are pets
- Ship forms a clean isolated cluster
- The clusters are tight and well-defined

This structure explains the 83% linear accuracy —
a straight line can cleanly separate most clusters.

### BYOL t-SNE

Class structure is visible but clusters are more diffuse and overlapping.
The global organization is weaker — more points from different classes
mixed in the center. This directly explains the lower 76.97% linear accuracy.

### The Key Insight

The fact that automobile and truck ended up near each other,
and dog and cat ended up near each other, was never programmed.
The model discovered that visual similarity correlates with
semantic category — entirely from unlabeled data.

---

## Final Comparison

### Results Table

| Metric | SimCLR | BYOL |
|---|---|---|
| Contrastive accuracy | 83.8% | 88.0% |
| **Linear eval (test)** | **83.01%** | **76.97%** |
| Total parameters | 11.5M | 23.1M |
| Needs negatives | Yes | No |
| Batch size sensitive | Very | Less |
| Training stability | Good | Better |
| Loss scale | ~4.5 | ~0.42 |

### Baselines

| Method | Test Accuracy |
|---|---|
| Random guess (10 classes) | 10.00% |
| BYOL linear eval (ours) | 76.97% |
| SimCLR linear eval (ours) | 83.01% |
| Fully supervised ResNet-18 | ~93.00% |
| SimCLR paper (ResNet-50, 1000 ep) | ~90.00% |

### Why SimCLR Won at This Scale

- **More negatives** — 510 negatives per anchor forces harder discrimination
- **Faster convergence** — contrastive task gives strong signal from epoch 1
- **Scale mismatch** — BYOL was designed for ResNet-50 on ImageNet,
  not ResNet-18 on CIFAR-10
- **Epochs** — BYOL needs 300-1000 epochs to fully converge;
  we trained both for 100

### Why BYOL Would Win at Larger Scale

- No sensitivity to batch size — works well with small batches
- More stable training — no temperature tuning needed
- Better representations at 1000 epochs with large encoders
- The original paper showed BYOL matching or exceeding SimCLR
  on ImageNet with ResNet-50

---

## Key Takeaways

**Self-supervised learning works.** Starting from zero labels,
SimCLR achieved 83% on CIFAR-10 — 73 percentage points above random.
The representations were rich enough that a single linear layer
could classify 8 out of 10 images correctly.

**The augmentation strategy defines what the model learns.**
The encoder learns to be invariant to whatever augmentations are applied.
Color jitter → color invariance. Random crop → location invariance.
The choice of augmentations directly shapes the representation space.

**Contrastive accuracy ≠ representation quality.**
BYOL had higher contrastive accuracy (88% vs 83.8%) but lower
linear eval (76.97% vs 83.01%). A model can get good at its
pretraining task without learning the most transferable representations.

**Negatives matter at small scale.**
SimCLR's 510 negatives per step create a harder, more informative task
at 100 epochs. BYOL's gentler learning signal needs more time.

**The t-SNE plot is the real proof.**
10 clean clusters, organized by semantic similarity, from zero labels.
Dog near cat. Truck near automobile. Ship isolated.
The model discovered the structure of the visual world on its own.

---

## What's Next

- Train both models for 300+ epochs and compare again
- Swap ResNet-18 for ResNet-50 and measure the gap
- Try DINO — a method that combines BYOL's architecture
  with a different self-distillation objective
- Experiment with different augmentation strategies and
  measure how each invariance affects downstream performance
- Try fine-tuning (unfreeze encoder) instead of linear evaluation
  and compare the two evaluation protocols

---

*Built from scratch. No pretrained weights. No labels during training.*
*Just augmentations, a loss function, and 100 epochs.*

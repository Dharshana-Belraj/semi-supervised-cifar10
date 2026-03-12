# Semi-Supervised Learning on CIFAR-10
## Confidence-Calibrated Pseudo-Labeling with MC-Dropout

---

## Project Overview

This project implements a **semi-supervised deep learning system** that learns from both labeled and unlabeled CIFAR-10 data using an innovative **confidence-calibrated pseudo-labeling** approach.

### The Core Innovation

Standard pseudo-labeling uses a fixed softmax threshold (e.g., `max(softmax) > 0.85`).  
**Problem:** Neural networks are systematically overconfident — a model can output 0.90 for a wrong prediction.

Our approach uses **two innovations**:

| Component | What it does | Why it matters |
|---|---|---|
| **MC-Dropout inference** | N stochastic forward passes with dropout ON | Gets a *distribution* over predictions, not just a point estimate |
| **Predictive entropy filter** | Only accept samples with low entropy AND high confidence | Rejects uncertain predictions even if softmax looks confident |
| **Adaptive thresholding** | Confidence threshold relaxes each round | Curriculum learning — easy samples first, hard ones later |

---

## Project Structure

```
semi_supervised_cifar10/
├── main.py                      ← Entry point: run both experiments & all plots
├── requirements.txt
├── models/
│   └── network.py               ← CIFARResNet with MC-Dropout support
├── training/
│   ├── supervised.py            ← Experiment A: supervised baseline
│   └── pseudo_label.py          ← Experiment B: semi-supervised (CORE INNOVATION)
├── utils/
│   ├── data_loader.py           ← CIFAR-10 split into labeled / unlabeled / test
│   ├── metrics.py               ← Accuracy, ECE, detailed report
│   └── visualize.py             ← 6 publication-quality plots
└── results/                     ← Auto-created: plots + saved models
```

---

## Setup

```bash
# 1. Clone / download the project
cd semi_supervised_cifar10

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full experiment
python main.py

# 4. Quick debug run (few epochs)
python main.py --quick

# 5. Harder experiment: fewer labels (makes semi-supervised gain larger)
python main.py --labeled_per_class 100   # only 1000 labeled total
```

---

## Algorithm Walkthrough

### Phase 1 — Supervised Warmup (30 epochs)
Train only on labeled data to build a reliable initial model.  
This is critical: pseudo-labels from a random model would be garbage.

### Phase 2 — Iterative Pseudo-Labeling (4 rounds × 22 epochs each)

Each round:

```
1. SET THRESHOLDS (adaptive — tighter in early rounds)
       Round 1: conf ≥ 0.95, entropy ≤ 0.20
       Round 4: conf ≥ 0.85, entropy ≤ 0.45

2. MC-DROPOUT INFERENCE on all unlabeled samples
       for each unlabeled image:
           run 20 stochastic forward passes (dropout ON)
           compute mean softmax → mean_probs
           compute predictive entropy = -Σ p log p

3. SELECT pseudo-labels (DUAL CRITERION)
       accept if: max(mean_probs) ≥ conf_threshold
                  AND entropy ≤ entropy_threshold

4. TRAIN on labeled + accepted pseudo-labeled data
       skip rejected samples (label == -1)
```

---

## Key Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `labeled_per_class` | 400 | Labeled samples per class (4000 total) |
| `warmup_epochs` | 30 | Pure supervised phase before pseudo-labeling |
| `pseudo_rounds` | 4 | Number of pseudo-label refresh cycles |
| `total_epochs` | 120 | Total training budget |
| `mc_passes` | 20 | MC-Dropout forward passes per inference |
| `initial_conf_threshold` | 0.95 | Strictest threshold (round 1) |
| `final_conf_threshold` | 0.85 | Relaxed threshold (last round) |
| `dropout_rate` | 0.15 | Network dropout (active during MC inference) |

---

## Output Plots

| File | Description |
|---|---|
| `00_summary_dashboard.png` | Full overview — all key metrics in one figure |
| `01_training_curves.png` | Supervised vs semi-supervised accuracy & loss |
| `02_confidence_histogram.png` | MC-Dropout confidence & entropy distributions |
| `03_calibration_diagram.png` | Reliability diagrams + ECE comparison |
| `04_pseudo_stats.png` | Pseudo-label counts and confidence per round |
| `05_per_class_accuracy.png` | Per-class accuracy comparison with gain annotations |

---

## Expected Results

With 400 labeled samples per class (4000 total out of 50000):

| Method | Test Accuracy | ECE |
|---|---|---|
| Supervised only | ~74–77% | ~0.08 |
| Semi-supervised (ours) | ~79–83% | ~0.05 |
| **Improvement** | **+4–7%** | **better calibrated** |

With only 100 labeled/class (1000 total), the gain is even larger (~8–12%).

---

## Concepts Demonstrated

- **Semi-supervised learning** — leveraging unlabeled data
- **Pseudo-labeling** — using model predictions as training signal
- **Monte Carlo Dropout** — Bayesian approximation for uncertainty estimation
- **Predictive entropy** — information-theoretic uncertainty measure
- **Curriculum learning** — adaptive difficulty scheduling
- **Calibration (ECE)** — measuring if confidence = accuracy
- **ResNet architecture** — skip connections, batch normalization
- **Cosine LR annealing** — smooth learning rate decay
- **Label smoothing** — prevents overconfident predictions

---

## References

- Srivastava et al. (2014) — Dropout as a Bayesian Approximation
- Lee (2013) — Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method
- Gal & Ghahramani (2016) — MC-Dropout for Uncertainty Estimation
- Guo et al. (2017) — On Calibration of Modern Neural Networks

"""
visualize.py — All plots for the semi-supervised learning experiment.

Generates publication-quality figures:
  1. Training curves:    supervised vs semi-supervised accuracy over epochs
  2. Confidence histogram: distribution of model confidence (pre vs post pseudo)
  3. Calibration diagram: reliability diagram with ECE comparison
  4. Pseudo-label stats:  accepted count and mean confidence per round
  5. Per-class accuracy:  heatmap showing which classes improved most
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import os

# ── Style ─────────────────────────────────────────────────────────────────────
STYLE = {
    "supervised":   {"color": "#e74c3c", "ls": "--", "lw": 2.0, "label": "Supervised only"},
    "semi":         {"color": "#2ecc71", "ls": "-",  "lw": 2.2, "label": "Semi-supervised (ours)"},
    "bg":           "#0f1118",
    "panel":        "#1a1e2a",
    "grid":         "#2a3040",
    "text":         "#dce3ef",
    "accent":       "#5b9cf6",
}

plt.rcParams.update({
    "figure.facecolor":  STYLE["bg"],
    "axes.facecolor":    STYLE["panel"],
    "axes.edgecolor":    STYLE["grid"],
    "axes.labelcolor":   STYLE["text"],
    "xtick.color":       STYLE["text"],
    "ytick.color":       STYLE["text"],
    "text.color":        STYLE["text"],
    "grid.color":        STYLE["grid"],
    "grid.linewidth":    0.5,
    "font.family":       "DejaVu Sans",
    "legend.facecolor":  STYLE["panel"],
    "legend.edgecolor":  STYLE["grid"],
    "savefig.facecolor": STYLE["bg"],
    "savefig.dpi":       180,
})


def save(fig, path, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    full = os.path.join(out_dir, path)
    fig.savefig(full, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {full}")
    return full


# ─────────────────────────────────────────────────────────────────────────────
# 1. Training curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(sup_logger, semi_logger, out_dir="results"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("Supervised vs Confidence-Calibrated Semi-Supervised",
                 fontsize=14, fontweight="bold", y=1.01)

    epochs_sup  = sup_logger.epochs
    epochs_semi = semi_logger.epochs

    for ax, key, ylabel in zip(
        axes,
        ["test_acc", "train_loss"],
        ["Test Accuracy", "Train Loss"]
    ):
        y_sup  = sup_logger.get(key)
        y_semi = semi_logger.get(key)

        if key == "test_acc":
            y_sup  = [v * 100 for v in y_sup]
            y_semi = [v * 100 for v in y_semi]

        ax.plot(epochs_sup,  y_sup,  **STYLE["supervised"])
        ax.plot(epochs_semi, y_semi, **STYLE["semi"])

        # Mark pseudo-label rounds for semi
        for r in semi_logger.records:
            if r.get("pseudo_count", 0) > 0 and r.get("phase", "").endswith("_1"):
                ax.axvline(r["epoch"], color="#f39c12", ls=":", lw=1, alpha=0.6)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

        if key == "test_acc":
            best_sup  = max(y_sup)
            best_semi = max(y_semi)
            ax.axhline(best_sup,  color=STYLE["supervised"]["color"], ls=":", alpha=0.4)
            ax.axhline(best_semi, color=STYLE["semi"]["color"],        ls=":", alpha=0.4)
            ax.text(epochs_sup[-1] * 0.02, best_sup  + 0.4,
                    f"Best: {best_sup:.1f}%",  color=STYLE["supervised"]["color"], fontsize=8)
            ax.text(epochs_semi[-1] * 0.02, best_semi + 0.4,
                    f"Best: {best_semi:.1f}%", color=STYLE["semi"]["color"],        fontsize=8)

    plt.tight_layout()
    return save(fig, "01_training_curves.png", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Confidence histogram
# ─────────────────────────────────────────────────────────────────────────────

def plot_confidence_histogram(confs_before, confs_after,
                               entropy_before, entropy_after,
                               threshold, out_dir="results"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("MC-Dropout Confidence & Entropy Distributions",
                 fontsize=14, fontweight="bold")

    # Confidence
    ax = axes[0]
    bins = np.linspace(0, 1, 50)
    ax.hist(confs_before, bins=bins, alpha=0.55, color="#e74c3c", label="After warmup")
    ax.hist(confs_after,  bins=bins, alpha=0.55, color="#2ecc71", label="After full training")
    ax.axvline(threshold, color="#f39c12", lw=1.5, ls="--", label=f"Threshold={threshold:.2f}")
    ax.set_xlabel("Max Predicted Probability")
    ax.set_ylabel("Count")
    ax.set_title("Confidence Distribution")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Entropy
    ax = axes[1]
    bins_e = np.linspace(0, np.log(10) + 0.1, 50)
    ax.hist(entropy_before, bins=bins_e, alpha=0.55, color="#e74c3c", label="After warmup")
    ax.hist(entropy_after,  bins=bins_e, alpha=0.55, color="#2ecc71", label="After full training")
    ax.set_xlabel("Predictive Entropy (nats)")
    ax.set_ylabel("Count")
    ax.set_title("Uncertainty (MC-Dropout Entropy)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return save(fig, "02_confidence_histogram.png", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Calibration reliability diagram
# ─────────────────────────────────────────────────────────────────────────────

def plot_calibration(bin_accs_sup, bin_confs_sup, ece_sup,
                     bin_accs_semi, bin_confs_semi, ece_semi,
                     out_dir="results"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("Calibration: Reliability Diagrams", fontsize=14, fontweight="bold")

    data = [
        (bin_accs_sup,  bin_confs_sup,  ece_sup,  "Supervised only",      STYLE["supervised"]["color"]),
        (bin_accs_semi, bin_confs_semi, ece_semi, "Semi-supervised (ours)", STYLE["semi"]["color"]),
    ]

    for ax, (bin_accs, bin_confs, ece, label, color) in zip(axes, data):
        ax.plot([0, 1], [0, 1], "w--", lw=1.5, alpha=0.5, label="Perfect calibration")
        ax.bar(bin_confs, bin_accs, width=0.05, alpha=0.75, color=color,
               label=f"{label}\nECE={ece:.4f}")
        ax.bar(bin_confs, bin_confs, width=0.05, alpha=0.2, color="white")

        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(label)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return save(fig, "03_calibration_diagram.png", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Pseudo-label stats per round
# ─────────────────────────────────────────────────────────────────────────────

def plot_pseudo_stats(pseudo_stats, out_dir="results"):
    if not pseudo_stats:
        return None

    rounds     = [s["round"] for s in pseudo_stats]
    counts     = [s["n_pseudo"] for s in pseudo_stats]
    conf_vals  = [s["mean_confidence_selected"] for s in pseudo_stats]
    thresholds = [s["conf_threshold"] for s in pseudo_stats]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("Pseudo-Label Statistics per Round", fontsize=14, fontweight="bold")

    # Count
    ax = axes[0]
    ax.bar(rounds, counts, color=STYLE["accent"], alpha=0.85)
    ax.set_xlabel("Round")
    ax.set_ylabel("Pseudo-labels accepted")
    ax.set_title("Accepted Pseudo-labels per Round")
    ax.set_xticks(rounds)
    ax.grid(True, alpha=0.3, axis="y")

    # Confidence + threshold
    ax = axes[1]
    ax.plot(rounds, conf_vals,  "o-", color="#2ecc71", lw=2, label="Mean confidence (selected)")
    ax.plot(rounds, thresholds, "s--", color="#f39c12", lw=1.5, label="Conf threshold")
    ax.set_xlabel("Round")
    ax.set_ylabel("Confidence")
    ax.set_title("Confidence Threshold vs. Selected Confidence")
    ax.set_ylim(0.7, 1.0)
    ax.set_xticks(rounds)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return save(fig, "04_pseudo_stats.png", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Per-class accuracy comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_per_class_accuracy(preds_sup, labels_sup,
                             preds_semi, labels_semi,
                             class_names, out_dir="results"):
    num_classes = len(class_names)
    acc_sup  = np.zeros(num_classes)
    acc_semi = np.zeros(num_classes)

    for c in range(num_classes):
        mask_sup  = labels_sup  == c
        mask_semi = labels_semi == c
        if mask_sup.sum() > 0:
            acc_sup[c]  = (preds_sup[mask_sup]   == c).mean()
        if mask_semi.sum() > 0:
            acc_semi[c] = (preds_semi[mask_semi]  == c).mean()

    x     = np.arange(num_classes)
    width = 0.35

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle("Per-Class Accuracy: Supervised vs Semi-Supervised",
                 fontsize=14, fontweight="bold")

    bars_sup  = ax.bar(x - width/2, acc_sup  * 100, width,
                       color=STYLE["supervised"]["color"], alpha=0.8, label="Supervised only")
    bars_semi = ax.bar(x + width/2, acc_semi * 100, width,
                       color=STYLE["semi"]["color"],        alpha=0.8, label="Semi-supervised (ours)")

    # Annotate gains
    for c in range(num_classes):
        gain = (acc_semi[c] - acc_sup[c]) * 100
        col  = "#2ecc71" if gain >= 0 else "#e74c3c"
        ax.text(x[c] + width/2, acc_semi[c] * 100 + 0.5,
                f"{gain:+.1f}", ha="center", va="bottom", fontsize=7.5, color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    return save(fig, "05_per_class_accuracy.png", out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Summary dashboard
# ─────────────────────────────────────────────────────────────────────────────

def plot_summary_dashboard(sup_logger, semi_logger, pseudo_stats,
                            ece_sup, ece_semi, out_dir="results"):
    fig = plt.figure(figsize=(15, 9))
    fig.suptitle("Semi-Supervised Learning with Confidence-Calibrated Pseudo-Labeling\n"
                 "CIFAR-10 Results Summary",
                 fontsize=16, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Accuracy curve ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    epochs_sup  = sup_logger.epochs
    epochs_semi = semi_logger.epochs
    acc_sup  = [v * 100 for v in sup_logger.get("test_acc")]
    acc_semi = [v * 100 for v in semi_logger.get("test_acc")]

    ax1.plot(epochs_sup,  acc_sup,  **STYLE["supervised"])
    ax1.plot(epochs_semi, acc_semi, **STYLE["semi"])
    ax1.fill_between(epochs_semi, acc_sup[:len(acc_semi)], acc_semi,
                     alpha=0.12, color=STYLE["semi"]["color"], label="Improvement region")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("Test Accuracy Over Training")
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

    # ── Summary stats ────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis("off")
    best_sup  = max(acc_sup)
    best_semi = max(acc_semi)
    gain      = best_semi - best_sup

    summary_text = (
        f"{'RESULTS':^28}\n"
        f"{'─'*28}\n"
        f"Labeled samples:    {sup_logger.records[0].get('train_acc', 0)*100:.0f}% init\n"
        f"\n"
        f"Supervised only:\n"
        f"  Best acc: {best_sup:.2f}%\n"
        f"  ECE:      {ece_sup:.4f}\n"
        f"\n"
        f"Semi-supervised:\n"
        f"  Best acc: {best_semi:.2f}%\n"
        f"  ECE:      {ece_semi:.4f}\n"
        f"\n"
        f"Improvement: +{gain:.2f}%\n"
        f"ECE gain:    {ece_sup-ece_semi:+.4f}\n"
    )
    ax2.text(0.05, 0.95, summary_text, transform=ax2.transAxes,
             fontsize=10, va="top", fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.6", facecolor=STYLE["panel"],
                       edgecolor=STYLE["accent"], alpha=0.9))

    # ── Pseudo-label counts ───────────────────────────────────────────────────
    if pseudo_stats:
        ax3 = fig.add_subplot(gs[1, 0])
        rounds = [s["round"] for s in pseudo_stats]
        counts = [s["n_pseudo"] for s in pseudo_stats]
        ax3.bar(rounds, counts, color=STYLE["accent"], alpha=0.85)
        ax3.set_xlabel("Round"); ax3.set_ylabel("Accepted pseudo-labels")
        ax3.set_title("Pseudo-labels per Round")
        ax3.set_xticks(rounds); ax3.grid(True, alpha=0.3, axis="y")

    # ── Confidence threshold schedule ─────────────────────────────────────────
    if pseudo_stats:
        ax4 = fig.add_subplot(gs[1, 1])
        thresholds = [s["conf_threshold"] for s in pseudo_stats]
        confs      = [s["mean_confidence_selected"] for s in pseudo_stats]
        ax4.plot(rounds, confs,      "o-", color="#2ecc71", lw=2, label="Mean conf (selected)")
        ax4.plot(rounds, thresholds, "s--", color="#f39c12", lw=1.5, label="Threshold")
        ax4.set_xlabel("Round"); ax4.set_ylabel("Confidence")
        ax4.set_title("Adaptive Threshold Schedule")
        ax4.set_ylim(0.75, 1.0); ax4.set_xticks(rounds)
        ax4.legend(fontsize=8); ax4.grid(True, alpha=0.3)

    # ── Loss curve ────────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    loss_sup  = sup_logger.get("train_loss")
    loss_semi = semi_logger.get("train_loss")
    ax5.plot(epochs_sup,  loss_sup,  **{**STYLE["supervised"], "label": "Supervised"})
    ax5.plot(epochs_semi, loss_semi, **{**STYLE["semi"],        "label": "Semi-supervised"})
    ax5.set_xlabel("Epoch"); ax5.set_ylabel("Train Loss")
    ax5.set_title("Training Loss")
    ax5.legend(fontsize=9); ax5.grid(True, alpha=0.3)

    return save(fig, "00_summary_dashboard.png", out_dir)

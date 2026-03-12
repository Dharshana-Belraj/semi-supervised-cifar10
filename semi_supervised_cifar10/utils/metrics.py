"""
metrics.py — Evaluation, calibration, and logging utilities.
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix


def accuracy(model, loader, device):
    """Top-1 accuracy on a DataLoader."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return correct / total


def detailed_report(model, loader, device, class_names):
    """Full classification report + confusion matrix."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs  = imgs.to(device)
            preds = model(imgs).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    cm = confusion_matrix(all_labels, all_preds)
    return np.array(all_preds), np.array(all_labels), cm


def expected_calibration_error(probs, labels, n_bins=15):
    """
    Expected Calibration Error (ECE).
    Lower = better-calibrated confidence.

    Args:
        probs  : [N, C] softmax probabilities
        labels : [N]    ground truth class indices

    Returns:
        ece    : scalar
        bin_accs, bin_confs, bin_counts : arrays for plotting
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    corrects    = (predictions == labels)

    bin_edges  = np.linspace(0, 1, n_bins + 1)
    bin_accs   = np.zeros(n_bins)
    bin_confs  = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask   = (confidences >= lo) & (confidences < hi)
        if mask.sum() > 0:
            bin_accs[i]   = corrects[mask].mean()
            bin_confs[i]  = confidences[mask].mean()
            bin_counts[i] = mask.sum()

    ece = (np.abs(bin_accs - bin_confs) * bin_counts / len(labels)).sum()
    return ece, bin_accs, bin_confs, bin_counts


def collect_probs_and_labels(model, loader, device, mc_passes=0):
    """
    Collect softmax probs and true labels from a loader.

    Args:
        mc_passes : if > 0, use MC-Dropout with this many forward passes
    """
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            if mc_passes > 0:
                probs, _, _ = model.predict_with_uncertainty(imgs, n_passes=mc_passes, device=device)
            else:
                logits = model(imgs)
                probs  = F.softmax(logits, dim=-1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.vstack(all_probs), np.concatenate(all_labels)


class TrainingLogger:
    """Tracks per-epoch metrics for both supervised and semi-supervised runs."""

    def __init__(self, name="run"):
        self.name   = name
        self.epochs = []
        self.records = []

    def log(self, epoch, **kwargs):
        self.epochs.append(epoch)
        kwargs["epoch"] = epoch
        self.records.append(kwargs)

    def get(self, key):
        return [r.get(key, None) for r in self.records]

    def summary(self):
        best_acc = max(r.get("test_acc", 0) for r in self.records)
        print(f"\n[{self.name}] Best test accuracy: {best_acc*100:.2f}%")
        return best_acc

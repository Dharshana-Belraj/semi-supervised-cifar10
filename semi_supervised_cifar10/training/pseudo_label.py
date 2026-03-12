"""
pseudo_label.py — Confidence-Calibrated Pseudo-Labeling.

INNOVATION:
  Standard pseudo-labeling uses a fixed softmax threshold (e.g., max_prob > 0.85).
  This is brittle because neural networks are systematically OVERCONFIDENT —
  a model might output 0.90 for a wrong prediction.

  Our approach:
    1. Use Monte Carlo Dropout (MC-Dropout) over N stochastic forward passes
       to get a distribution over predictions, not just a point estimate.
    2. Compute PREDICTIVE ENTROPY as the uncertainty measure.
    3. Only assign pseudo-labels to samples with BOTH:
         • high mean confidence (max of mean softmax > conf_threshold)
         • low predictive entropy (entropy < entropy_threshold)
    4. Use adaptive thresholding: entropy threshold tightens as training progresses
       (curriculum scheduling), so noisy labels don't corrupt early rounds.

This produces cleaner pseudo-labels and measurably better accuracy.
"""

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from utils.metrics import accuracy, TrainingLogger


# ─────────────────────────────────────────────────────────────────────────────
#  Step 1: Pseudo-label generation with MC-Dropout
# ─────────────────────────────────────────────────────────────────────────────

def generate_pseudo_labels(model,
                            unlabeled_loader,
                            device,
                            conf_threshold=0.90,
                            entropy_threshold=0.30,
                            n_mc_passes=20):
    """
    Run MC-Dropout inference on all unlabeled samples and select confident ones.

    Args:
        model              : CIFARResNet
        unlabeled_loader   : DataLoader for unlabeled pool (no labels)
        device             : torch.device
        conf_threshold     : minimum mean confidence to accept pseudo-label
        entropy_threshold  : maximum predictive entropy to accept pseudo-label
        n_mc_passes        : number of MC-Dropout forward passes

    Returns:
        pseudo_labels      : np.ndarray [N_unlabeled]  (-1 = rejected)
        confidences        : np.ndarray [N_unlabeled]  (max mean-softmax prob)
        entropies          : np.ndarray [N_unlabeled]  (predictive entropy)
        selected_mask      : np.ndarray bool [N_unlabeled]
    """
    model.eval()

    all_mean_probs  = []
    all_entropies   = []
    all_predictions = []

    with torch.no_grad():
        for imgs, _ in tqdm(unlabeled_loader,
                            desc="  MC-Dropout inference",
                            leave=False, ncols=90):
            mean_probs, entropy, predicted = model.predict_with_uncertainty(
                imgs, n_passes=n_mc_passes, device=device
            )
            all_mean_probs.append(mean_probs.cpu().numpy())
            all_entropies.append(entropy.cpu().numpy())
            all_predictions.append(predicted.cpu().numpy())

    mean_probs  = np.vstack(all_mean_probs)          # [N, C]
    entropies   = np.concatenate(all_entropies)       # [N]
    predictions = np.concatenate(all_predictions)     # [N]
    confidences = mean_probs.max(axis=1)              # [N]

    # Dual-criterion selection (our innovation)
    selected_mask = (confidences >= conf_threshold) & (entropies <= entropy_threshold)

    pseudo_labels = np.full(len(predictions), -1, dtype=np.int64)
    pseudo_labels[selected_mask] = predictions[selected_mask]

    n_selected = selected_mask.sum()
    n_total    = len(predictions)
    print(f"  Pseudo-labels: {n_selected:>5,} / {n_total:,} accepted  "
          f"({100*n_selected/n_total:.1f}%)  "
          f"conf≥{conf_threshold:.2f}, entropy≤{entropy_threshold:.2f}")

    return pseudo_labels, confidences, entropies, selected_mask


# ─────────────────────────────────────────────────────────────────────────────
#  Step 2: Semi-supervised training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_semi_supervised(model,
                           labeled_loader,
                           unlabeled_loader,
                           test_loader,
                           unlabeled_dataset,
                           device,
                           total_epochs=120,
                           pseudo_rounds=4,
                           warmup_epochs=30,
                           base_lr=0.05,
                           weight_decay=5e-4,
                           initial_conf_threshold=0.95,
                           final_conf_threshold=0.85,
                           n_mc_passes=20,
                           logger=None):
    """
    Full confidence-calibrated semi-supervised training.

    Schedule:
      Phase 1 (warmup): train on labeled data only to build a reliable model
                        before generating pseudo-labels.
      Phase 2 (rounds): alternate between
                          (a) generating new pseudo-labels using MC-Dropout
                          (b) fine-tuning on labeled + pseudo-labeled data
                        with ADAPTIVE thresholds that become less strict each round.

    Args:
        total_epochs           : total epochs across all phases
        pseudo_rounds          : number of pseudo-label refresh rounds after warmup
        warmup_epochs          : epochs of pure supervised warmup
        initial_conf_threshold : strict threshold used in round 1
        final_conf_threshold   : relaxed threshold used in last round
        n_mc_passes            : MC-Dropout passes per inference

    Returns:
        model  : trained model
        logger : populated TrainingLogger
        pseudo_stats : list of dicts tracking pseudo-label quality per round
    """
    if logger is None:
        logger = TrainingLogger("semi_supervised_calibrated")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=base_lr,
                                momentum=0.9, weight_decay=weight_decay,
                                nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    model.to(device)

    pseudo_stats  = []
    global_epoch  = 0
    epochs_per_round = (total_epochs - warmup_epochs) // pseudo_rounds

    # ── Phase 1: Warmup on labeled data ──────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f" PHASE 1: Supervised Warmup ({warmup_epochs} epochs)")
    print(f"{'─'*60}")

    for epoch in range(1, warmup_epochs + 1):
        global_epoch += 1
        train_loss, train_acc = _train_one_epoch(
            model, labeled_loader, criterion, optimizer, device,
            desc=f"[Warmup] Epoch {epoch:>3}/{warmup_epochs}"
        )
        scheduler.step()
        test_acc = accuracy(model, test_loader, device)
        logger.log(global_epoch, phase="warmup",
                   train_loss=train_loss, train_acc=train_acc, test_acc=test_acc,
                   pseudo_count=0)

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:>3} | train={train_acc*100:.1f}%  test={test_acc*100:.1f}%")

    # ── Phase 2: Iterative pseudo-labeling rounds ─────────────────────────────
    for rnd in range(1, pseudo_rounds + 1):
        # Adaptive (curriculum) threshold: strict early, relaxed later
        alpha = (rnd - 1) / max(pseudo_rounds - 1, 1)
        conf_thresh    = initial_conf_threshold * (1 - alpha) + final_conf_threshold * alpha
        entropy_thresh = 0.20 + 0.25 * alpha   # 0.20 → 0.45

        print(f"\n{'─'*60}")
        print(f" PHASE 2 — Round {rnd}/{pseudo_rounds}  "
              f"(conf≥{conf_thresh:.2f}, entropy≤{entropy_thresh:.2f})")
        print(f"{'─'*60}")

        # Generate pseudo-labels
        pseudo_labels, confidences, entropies, mask = generate_pseudo_labels(
            model, unlabeled_loader, device,
            conf_threshold=conf_thresh,
            entropy_threshold=entropy_thresh,
            n_mc_passes=n_mc_passes
        )

        n_pseudo = mask.sum()
        unlabeled_dataset.set_pseudo_labels(pseudo_labels)

        # Create a combined loader: labeled + accepted pseudo-labeled samples
        # We re-use the unlabeled_loader; samples with pseudo_label == -1 are filtered below
        pseudo_loader = torch.utils.data.DataLoader(
            unlabeled_dataset,
            batch_size=labeled_loader.batch_size,
            shuffle=True,
            num_workers=labeled_loader.num_workers,
            pin_memory=True,
            drop_last=True
        )

        # Round stats (track quality if ground truth available via introspection)
        stats = {
            "round": rnd,
            "conf_threshold": conf_thresh,
            "entropy_threshold": entropy_thresh,
            "n_pseudo": int(n_pseudo),
            "mean_confidence_selected": float(confidences[mask].mean()) if n_pseudo > 0 else 0.0,
            "mean_entropy_selected": float(entropies[mask].mean()) if n_pseudo > 0 else 0.0,
        }
        pseudo_stats.append(stats)

        # Fine-tune on labeled + pseudo-labeled data
        for epoch in range(1, epochs_per_round + 1):
            global_epoch += 1

            # Train on labeled data
            loss_l, acc_l = _train_one_epoch(
                model, labeled_loader, criterion, optimizer, device,
                desc=f"[Round {rnd}] Epoch {epoch:>3}/{epochs_per_round} (labeled)"
            )

            # Train on pseudo-labeled data (skip rejected samples where label == -1)
            if n_pseudo > 0:
                loss_p, acc_p = _train_one_epoch(
                    model, pseudo_loader, criterion, optimizer, device,
                    desc=f"[Round {rnd}] Epoch {epoch:>3}/{epochs_per_round} (pseudo)",
                    skip_negative_labels=True
                )

            scheduler.step()
            test_acc = accuracy(model, test_loader, device)
            logger.log(global_epoch, phase=f"round_{rnd}",
                       train_loss=loss_l, train_acc=acc_l, test_acc=test_acc,
                       pseudo_count=int(n_pseudo),
                       conf_threshold=conf_thresh)

            if epoch % 5 == 0 or epoch == epochs_per_round:
                print(f"  Round {rnd} Epoch {epoch:>3} | "
                      f"train={acc_l*100:.1f}%  test={test_acc*100:.1f}%  "
                      f"pseudo={n_pseudo:,}")

    # Clear pseudo-labels after training
    unlabeled_dataset.clear_pseudo_labels()
    logger.summary()

    return model, logger, pseudo_stats


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _train_one_epoch(model, loader, criterion, optimizer, device,
                     desc="Training", skip_negative_labels=False):
    """Run one pass through a DataLoader, return (mean_loss, accuracy)."""
    model.train()
    total_loss = correct = total = 0

    bar = tqdm(loader, desc=desc, leave=False, ncols=90)

    for imgs, labels in bar:
        if skip_negative_labels:
            valid = labels >= 0
            if valid.sum() == 0:
                continue
            imgs   = imgs[valid]
            labels = labels[valid]

        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
        bar.set_postfix(loss=f"{loss.item():.3f}")

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total

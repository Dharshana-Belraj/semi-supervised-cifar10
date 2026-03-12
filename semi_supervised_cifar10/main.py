"""
main.py — Full experiment runner.

Runs two experiments and compares them:
  (A) Supervised baseline   — labeled data only
  (B) Semi-supervised       — labeled + unlabeled via confidence-calibrated pseudo-labeling

Usage:
    python main.py                        # i3 CPU-friendly run (default)
    python main.py --quick                # ultra-short debug run (~5 min)
    python main.py --full                 # full training (GPU recommended)
    python main.py --labeled_per_class 30 # fewer labels
"""

import argparse
import copy
import os
import torch
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))

from models.network          import CIFARResNet
from utils.data_loader       import create_splits, get_loaders
from utils.metrics           import (accuracy, detailed_report,
                                     expected_calibration_error,
                                     collect_probs_and_labels, TrainingLogger)
from utils.visualize         import (plot_training_curves, plot_confidence_histogram,
                                     plot_calibration, plot_pseudo_stats,
                                     plot_per_class_accuracy, plot_summary_dashboard)
from training.supervised     import train_supervised
from training.pseudo_label   import train_semi_supervised, generate_pseudo_labels


def parse_args():
    p = argparse.ArgumentParser(description="Semi-supervised CIFAR-10 with Pseudo-labeling")
    p.add_argument("--quick",             action="store_true",
                   help="Ultra-fast debug run (~5 min on i3)")
    p.add_argument("--full",              action="store_true",
                   help="Full training run (GPU recommended)")
    p.add_argument("--labeled_per_class", type=int, default=50,
                   help="Labeled samples per class (default: 50 = 500 total)")
    p.add_argument("--unlabeled_cap",     type=int, default=2000,
                   help="Max unlabeled samples to use (default: 2000)")
    p.add_argument("--test_cap",          type=int, default=2000,
                   help="Max test samples for evaluation (default: 2000)")
    p.add_argument("--data_dir",          type=str, default="./data")
    p.add_argument("--out_dir",           type=str, default="./results")
    p.add_argument("--seed",              type=int, default=42)
    p.add_argument("--batch_size",        type=int, default=32,
                   help="Batch size (default 32 for CPU)")
    p.add_argument("--num_workers",       type=int, default=0,
                   help="DataLoader workers (0 = main process, best for CPU)")
    p.add_argument("--mc_passes",         type=int, default=5,
                   help="MC-Dropout passes (default 5 for CPU speed)")
    return p.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Epoch / round settings per mode ──────────────────────────────────────
    if args.quick:
        # ~5-10 min on i3 CPU
        WARMUP_EPOCHS   = 3
        TOTAL_EPOCHS_S  = 6
        TOTAL_EPOCHS_SS = 12
        PSEUDO_ROUNDS   = 2
        MC_PASSES       = 3
        UNLABELED_CAP   = 500
        TEST_CAP        = 500
        LABELED_PC      = args.labeled_per_class
        print("\n[Quick mode] ~5-10 min on i3 CPU.\n")

    elif args.full:
        # Full quality (GPU recommended)
        WARMUP_EPOCHS   = 30
        TOTAL_EPOCHS_S  = 80
        TOTAL_EPOCHS_SS = 120
        PSEUDO_ROUNDS   = 4
        MC_PASSES       = args.mc_passes if args.mc_passes != 5 else 20
        UNLABELED_CAP   = None   # use all
        TEST_CAP        = None   # use all
        LABELED_PC      = 400
        print("\n[Full mode] GPU recommended for this setting.\n")

    else:
        # Default: i3 CPU-friendly (~30-60 min)
        WARMUP_EPOCHS   = 10
        TOTAL_EPOCHS_S  = 25
        TOTAL_EPOCHS_SS = 40
        PSEUDO_ROUNDS   = 3
        MC_PASSES       = args.mc_passes
        UNLABELED_CAP   = args.unlabeled_cap
        TEST_CAP        = args.test_cap
        LABELED_PC      = args.labeled_per_class
        print("\n[CPU mode] Optimised for i3 CPU (~30-60 min).\n")

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Semi-Supervised CIFAR-10  |  device={device}")
    print(f"  Labeled/class={LABELED_PC}  unlabeled_cap={UNLABELED_CAP}  "
          f"test_cap={TEST_CAP}")
    print(f"  batch_size={args.batch_size}  mc_passes={MC_PASSES}")
    print(f"{'='*60}\n")

    # ── 1. Data ───────────────────────────────────────────────────────────────
    labeled_ds, unlabeled_ds, test_ds, class_names = create_splits(
        data_root=args.data_dir,
        labeled_per_class=LABELED_PC,
        unlabeled_cap=UNLABELED_CAP,
        test_cap=TEST_CAP,
        seed=args.seed
    )
    labeled_loader, unlabeled_loader, test_loader, _ = get_loaders(
        labeled_ds, unlabeled_ds, test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # ── 2. Experiment A: Supervised baseline ──────────────────────────────────
    print(f"\n{'='*60}")
    print("  EXPERIMENT A: Supervised Baseline")
    print(f"{'='*60}")

    sup_model  = CIFARResNet(num_classes=10, dropout_rate=0.15, lightweight=True).to(device)
    sup_logger = TrainingLogger("supervised_baseline")

    sup_model, sup_logger = train_supervised(
        sup_model, labeled_loader, test_loader, device,
        epochs=TOTAL_EPOCHS_S,
        logger=sup_logger
    )

    # ── 3. Experiment B: Confidence-Calibrated Semi-Supervised ────────────────
    print(f"\n{'='*60}")
    print("  EXPERIMENT B: Semi-Supervised (Confidence-Calibrated Pseudo-Labeling)")
    print(f"{'='*60}")

    semi_model  = CIFARResNet(num_classes=10, dropout_rate=0.15, lightweight=True).to(device)
    semi_logger = TrainingLogger("semi_supervised_calibrated")

    semi_model, semi_logger, pseudo_stats = train_semi_supervised(
        semi_model,
        labeled_loader,
        unlabeled_loader,
        test_loader,
        unlabeled_ds,
        device,
        total_epochs=TOTAL_EPOCHS_SS,
        pseudo_rounds=PSEUDO_ROUNDS,
        warmup_epochs=WARMUP_EPOCHS,
        n_mc_passes=MC_PASSES,
        logger=semi_logger
    )
    torch.save(semi_model.state_dict(), os.path.join(args.out_dir, "semi_supervised_model.pth"))

    # ── 4. Evaluation ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  EVALUATION")
    print(f"{'='*60}")

    acc_sup  = accuracy(sup_model,  test_loader, device)
    acc_semi = accuracy(semi_model, test_loader, device)
    print(f"\n  Supervised baseline : {acc_sup*100:.2f}%")
    print(f"  Semi-supervised     : {acc_semi*100:.2f}%")
    print(f"  Improvement         : +{(acc_semi-acc_sup)*100:.2f}%\n")

    print("── Supervised detailed report ──")
    preds_sup, labels_sup, _ = detailed_report(
        sup_model, test_loader, device, class_names)

    print("── Semi-supervised detailed report ──")
    preds_semi, labels_semi, _ = detailed_report(
        semi_model, test_loader, device, class_names)

    # Calibration (MC-Dropout probs)
    print("\nComputing calibration (MC-Dropout)...")
    probs_sup,  labs_sup  = collect_probs_and_labels(
        sup_model,  test_loader, device, mc_passes=MC_PASSES)
    probs_semi, labs_semi = collect_probs_and_labels(
        semi_model, test_loader, device, mc_passes=MC_PASSES)

    ece_sup,  bin_accs_sup,  bin_confs_sup,  _ = expected_calibration_error(
        probs_sup,  labs_sup)
    ece_semi, bin_accs_semi, bin_confs_semi, _ = expected_calibration_error(
        probs_semi, labs_semi)

    print(f"  ECE (supervised):    {ece_sup:.4f}")
    print(f"  ECE (semi-supervised): {ece_semi:.4f}")

    # Confidence / entropy on unlabeled pool (before vs after training)
    print("\nGenerating pseudo-label confidence stats for plots...")
    # "Before" = supervised warmup model; "After" = full semi-supervised model
    pseudo_labels_sup,  confs_sup,  ents_sup,  _ = generate_pseudo_labels(
        sup_model, unlabeled_loader, device,
        conf_threshold=0.85, entropy_threshold=1.0, n_mc_passes=MC_PASSES
    )
    pseudo_labels_semi, confs_semi, ents_semi, _ = generate_pseudo_labels(
        semi_model, unlabeled_loader, device,
        conf_threshold=0.85, entropy_threshold=1.0, n_mc_passes=MC_PASSES
    )

    # ── 5. Plots ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  GENERATING PLOTS")
    print(f"{'='*60}\n")

    plot_training_curves(sup_logger, semi_logger, out_dir=args.out_dir)
    plot_confidence_histogram(
        confs_sup, confs_semi, ents_sup, ents_semi,
        threshold=0.90, out_dir=args.out_dir
    )
    plot_calibration(
        bin_accs_sup,  bin_confs_sup,  ece_sup,
        bin_accs_semi, bin_confs_semi, ece_semi,
        out_dir=args.out_dir
    )
    plot_pseudo_stats(pseudo_stats, out_dir=args.out_dir)
    plot_per_class_accuracy(
        preds_sup, labels_sup, preds_semi, labels_semi,
        class_names, out_dir=args.out_dir
    )
    plot_summary_dashboard(
        sup_logger, semi_logger, pseudo_stats,
        ece_sup, ece_semi, out_dir=args.out_dir
    )

    # ── 6. Final summary ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Labeled samples:    {LABELED_PC * 10:,} ({LABELED_PC}/class)")
    print(f"  Unlabeled samples:  {len(unlabeled_ds):,}")
    print(f"  Supervised acc:     {acc_sup*100:.2f}%   ECE={ece_sup:.4f}")
    print(f"  Semi-supervised:    {acc_semi*100:.2f}%   ECE={ece_semi:.4f}")
    print(f"  Accuracy gain:      +{(acc_semi-acc_sup)*100:.2f}%")
    print(f"  All plots saved to: {os.path.abspath(args.out_dir)}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

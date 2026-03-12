"""
supervised.py — Pure supervised baseline.
Trains ONLY on the labeled subset — no unlabeled data used.
This establishes the performance floor we aim to beat with pseudo-labeling.
"""

import torch
import torch.nn as nn
from tqdm import tqdm

from utils.metrics import accuracy, TrainingLogger


def train_supervised(model,
                     labeled_loader,
                     test_loader,
                     device,
                     epochs=80,
                     lr=0.1,
                     weight_decay=5e-4,
                     logger=None):
    """
    Standard supervised training with cosine LR schedule.

    Args:
        model          : CIFARResNet
        labeled_loader : DataLoader of (img, label) pairs
        test_loader    : evaluation DataLoader
        device         : torch.device
        epochs         : total training epochs
        lr             : initial learning rate (SGD with momentum)
        weight_decay   : L2 regularisation
        logger         : TrainingLogger instance (optional)

    Returns:
        model          : trained model
        logger         : populated TrainingLogger
    """
    if logger is None:
        logger = TrainingLogger("supervised_baseline")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                momentum=0.9, weight_decay=weight_decay,
                                nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = correct = total = 0

        bar = tqdm(labeled_loader,
                   desc=f"[Supervised] Epoch {epoch:>3}/{epochs}",
                   leave=False, ncols=90)

        for imgs, labels in bar:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds      = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += imgs.size(0)

            bar.set_postfix(loss=f"{loss.item():.3f}")

        scheduler.step()

        train_acc = correct / total
        test_acc  = accuracy(model, test_loader, device)
        cur_lr    = scheduler.get_last_lr()[0]

        logger.log(epoch,
                   train_loss=total_loss / total,
                   train_acc=train_acc,
                   test_acc=test_acc,
                   lr=cur_lr)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:>3} | "
                  f"train_acc={train_acc*100:.1f}%  "
                  f"test_acc={test_acc*100:.1f}%  "
                  f"lr={cur_lr:.5f}")

    logger.summary()
    return model, logger

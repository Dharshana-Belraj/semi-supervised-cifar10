"""
data_loader.py — CIFAR-10 loading with labeled / unlabeled split.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as T


# ── Augmentation pipelines ────────────────────────────────────────────────────

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

TRAIN_TRANSFORM = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.ToTensor(),
    T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

TEST_TRANSFORM = T.Compose([
    T.ToTensor(),
    T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ── Custom dataset wrappers ───────────────────────────────────────────────────

class LabeledDataset(Dataset):
    """Wraps a subset of CIFAR-10 with strong augmentation."""

    def __init__(self, data, targets, transform=None):
        self.data      = data
        self.targets   = targets
        self.transform = transform or TRAIN_TRANSFORM

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img   = self.data[idx]
        label = int(self.targets[idx])
        img   = T.ToPILImage()(img)
        img   = self.transform(img)
        return img, label


class UnlabeledDataset(Dataset):
    """
    Stores unlabeled images + optional pseudo-labels.
    pseudo_labels = None  → treated as truly unlabeled
    pseudo_labels = array → used as training signal
    """

    def __init__(self, data, transform=None):
        self.data         = data
        self.transform    = transform or TRAIN_TRANSFORM
        self.pseudo_labels = None

    def set_pseudo_labels(self, pseudo_labels):
        self.pseudo_labels = np.array(pseudo_labels)

    def clear_pseudo_labels(self):
        self.pseudo_labels = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img   = self.data[idx]
        img   = T.ToPILImage()(img)
        img   = self.transform(img)
        label = int(self.pseudo_labels[idx]) if self.pseudo_labels is not None else -1
        return img, label


# ── Split factory ─────────────────────────────────────────────────────────────

def create_splits(data_root='./data',
                  labeled_per_class=50,
                  unlabeled_cap=2000,
                  test_cap=2000,
                  seed=42):
    """
    Download CIFAR-10, split into labeled / unlabeled / test.

    Args:
        data_root          : where to store downloaded data
        labeled_per_class  : number of labeled samples per class (default 50 → 500 total)
        unlabeled_cap      : max unlabeled samples to use (default 2000, saves RAM/time)
        test_cap           : max test samples to evaluate on (default 2000)
        seed               : random seed for reproducibility

    Returns:
        labeled_dataset    : LabeledDataset
        unlabeled_dataset  : UnlabeledDataset  (no labels exposed)
        test_dataset       : torchvision dataset with TEST_TRANSFORM
        class_names        : list[str]
    """
    rng = np.random.default_rng(seed)

    # Download full training set (raw, no transform — we apply ourselves)
    raw_train = torchvision.datasets.CIFAR10(data_root, train=True,
                                              download=True, transform=None)
    raw_test  = torchvision.datasets.CIFAR10(data_root, train=False,
                                              download=True, transform=TEST_TRANSFORM)

    data    = raw_train.data                        # numpy [50000, 32, 32, 3]
    targets = np.array(raw_train.targets)           # numpy [50000]
    num_classes = 10

    labeled_idx   = []
    unlabeled_idx = []

    for cls in range(num_classes):
        cls_idx = np.where(targets == cls)[0]
        rng.shuffle(cls_idx)
        labeled_idx.extend(cls_idx[:labeled_per_class].tolist())
        unlabeled_idx.extend(cls_idx[labeled_per_class:].tolist())

    labeled_data    = data[labeled_idx]
    labeled_targets = targets[labeled_idx]
    unlabeled_data  = data[unlabeled_idx]

    # Cap unlabeled pool to save memory and compute time on CPU
    if unlabeled_cap and len(unlabeled_data) > unlabeled_cap:
        cap_idx        = rng.choice(len(unlabeled_data), unlabeled_cap, replace=False)
        unlabeled_data = unlabeled_data[cap_idx]

    labeled_dataset   = LabeledDataset(labeled_data, labeled_targets)
    unlabeled_dataset = UnlabeledDataset(unlabeled_data)

    # Cap test set to speed up evaluation on CPU
    if test_cap and len(raw_test) > test_cap:
        test_idx = rng.choice(len(raw_test), test_cap, replace=False).tolist()
        raw_test = torch.utils.data.Subset(raw_test, test_idx)

    print(f"[Data] Labeled:   {len(labeled_dataset):>6,} samples  ({labeled_per_class}/class)")
    print(f"[Data] Unlabeled: {len(unlabeled_dataset):>6,} samples (capped)")
    print(f"[Data] Test:      {len(raw_test):>6,} samples (capped)")

    return labeled_dataset, unlabeled_dataset, raw_test, CIFAR10_CLASSES


def get_loaders(labeled_dataset, unlabeled_dataset, test_dataset,
                batch_size=32, num_workers=0):
    """
    Create DataLoaders.

    Returns:
        labeled_loader   : DataLoader for labeled training
        unlabeled_loader : DataLoader for the unlabeled pool (label-free)
        test_loader      : DataLoader for evaluation
        pseudo_loader    : DataLoader for unlabeled data WITH pseudo-labels set
                           (only valid after calling unlabeled_dataset.set_pseudo_labels)
    """
    labeled_loader = DataLoader(
        labeled_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True
    )
    unlabeled_loader = DataLoader(
        unlabeled_dataset, batch_size=batch_size * 2,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=256,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )
    pseudo_loader = DataLoader(
        unlabeled_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True
    )
    return labeled_loader, unlabeled_loader, test_loader, pseudo_loader

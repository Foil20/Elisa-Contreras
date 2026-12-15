"""Shared code: seeds, data loading, models, perturbations, metrics."""
import io
import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

SEED = 42

# FAKE is the positive class (label 1), REAL is 0.
MODEL_CFG = {
    "cnn": {"img_size": 32, "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
    "resnet18": {"img_size": 64, "mean": (0.485, 0.456, 0.406),
                 "std": (0.229, 0.224, 0.225)},
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
class CifakeFolder(datasets.ImageFolder):
    """ImageFolder that returns label 1.0 for FAKE and 0.0 for REAL."""

    def __getitem__(self, i):
        img, y = super().__getitem__(i)
        return img, float(y == self.class_to_idx["FAKE"])


# Perturbations take and return a PIL image (applied BEFORE resize/normalize).
def perturb_blur(img, radius=1.0):
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def perturb_jpeg(img, quality=30):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make_noise(std=0.1, seed=0):
    rng = np.random.default_rng(seed)

    def add_noise(img):
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = np.clip(a + rng.normal(0, std, a.shape), 0, 1)
        return Image.fromarray((a * 255).round().astype(np.uint8))

    return add_noise


def get_perturbations():
    return {"clean": None, "blur": perturb_blur, "noise": make_noise(),
            "jpeg": perturb_jpeg}


def get_transform(model_name, train, perturbation=None):
    cfg = MODEL_CFG[model_name]
    t = []
    if perturbation is not None:
        t.append(transforms.Lambda(perturbation))
    if cfg["img_size"] != 32:
        t.append(transforms.Resize(cfg["img_size"]))
    if train:
        t.append(transforms.RandomHorizontalFlip())
    t += [transforms.ToTensor(), transforms.Normalize(cfg["mean"], cfg["std"])]
    return transforms.Compose(t)


def make_loaders(data_dir, model_name, batch_size=128, train_subset=None,
                 val_frac=0.1, num_workers=2, seed=SEED):
    """Train/val loaders. Val is carved out of the train folder (fixed seed);
    the test folder is never touched here."""
    train_dir = os.path.join(data_dir, "train")
    train_full = CifakeFolder(train_dir, get_transform(model_name, True))
    val_full = CifakeFolder(train_dir, get_transform(model_name, False))

    n = len(train_full)
    idx = np.random.default_rng(seed).permutation(n)
    n_val = int(n * val_frac)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    if train_subset:
        train_idx = train_idx[:train_subset]

    train_ds, val_ds = Subset(train_full, train_idx), Subset(val_full, val_idx)
    kw = dict(batch_size=batch_size, num_workers=num_workers,
              pin_memory=torch.cuda.is_available())
    info = {"train": len(train_ds), "val": len(val_ds)}
    return (DataLoader(train_ds, shuffle=True, **kw),
            DataLoader(val_ds, shuffle=False, **kw), info)


def make_test_loader(data_dir, model_name, perturbation=None, batch_size=256):
    ds = CifakeFolder(os.path.join(data_dir, "test"),
                      get_transform(model_name, False, perturbation))
    return ds, DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=0)


# -------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """3 conv blocks (Conv-BN-ReLU-MaxPool) -> Dropout -> Linear(1)."""

    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64),
                                      block(64, 128))  # 32 -> 4
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                        nn.Linear(128 * 4 * 4, 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


class ResNet18Binary(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.net = models.resnet18(weights="DEFAULT" if pretrained else None)
        self.net.fc = nn.Linear(512, 1)

    def forward(self, x):
        return self.net(x).squeeze(1)


def build_model(name, pretrained=True):
    if name == "cnn":
        return SmallCNN()
    if name == "resnet18":
        return ResNet18Binary(pretrained)
    raise ValueError(name)


# ------------------------------------------------------------- metrics
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.sigmoid(model(x.to(device))).cpu()
        probs.append(p)
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def compute_metrics(probs, labels, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
        "roc_auc": roc_auc_score(labels, probs),
        "confusion_matrix": confusion_matrix(labels, preds),
    }

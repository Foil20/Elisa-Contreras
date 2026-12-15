"""Evaluate trained models on the clean test set and on blur / noise / JPEG
versions of it. Writes results/ (CSV, markdown table, confusion matrices,
example grids).
    python evaluate.py --models cnn resnet18
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay

from common import (build_model, compute_metrics, get_device,
                    get_perturbations, make_test_loader, predict, set_seed)

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=["cnn", "resnet18"])
p.add_argument("--data-dir", default="data/cifake")
p.add_argument("--ckpt-dir", default="checkpoints")
p.add_argument("--out-dir", default="results")
args = p.parse_args()

set_seed(42)
device = get_device()
os.makedirs(args.out_dir, exist_ok=True)
perturbations = get_perturbations()
rows, cms = [], {}

for name in args.models:
    model = build_model(name, pretrained=False).to(device)
    model.load_state_dict(torch.load(
        os.path.join(args.ckpt_dir, f"{name}_best.pt"), map_location=device))

    for cond, fn in perturbations.items():
        ds, loader = make_test_loader(args.data_dir, name, fn)
        probs, labels = predict(model, loader, device)
        m = compute_metrics(probs, labels)
        cms[(name, cond)] = m["confusion_matrix"]
        rows.append({"model": name, "condition": cond,
                     "accuracy": m["accuracy"], "f1": m["f1"],
                     "roc_auc": m["roc_auc"]})
        print(f"{name:9s} {cond:6s} acc={m['accuracy']:.4f} "
              f"f1={m['f1']:.4f} auc={m['roc_auc']:.4f}")

        if cond == "clean":  # save example predictions
            preds = (probs >= 0.5).astype(int)
            rng = np.random.default_rng(0)
            right = rng.permutation(np.where(preds == labels)[0])[:4]
            wrong = rng.permutation(np.where(preds != labels)[0])[:4]
            fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
            for r, (title, idxs) in enumerate([("Correct", right),
                                               ("Wrong", wrong)]):
                for c in range(4):
                    ax = axes[r][c]
                    ax.axis("off")
                    if c < len(idxs):
                        i = idxs[c]
                        ax.imshow(Image.open(ds.samples[i][0]).convert("RGB"))
                        true = "FAKE" if labels[i] == 1 else "REAL"
                        ax.set_title(f"{title}\ntrue={true} P(fake)={probs[i]:.2f}",
                                     fontsize=8)
            plt.suptitle(f"{name}: example test predictions")
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, f"{name}_examples.png"), dpi=150)
            plt.close()

# ---- tables
df = pd.DataFrame(rows)
df.to_csv(os.path.join(args.out_dir, "results.csv"), index=False)
pivot = df.pivot(index="condition", columns="model", values=["f1", "roc_auc"])
pivot = pivot.reindex(["clean", "blur", "noise", "jpeg"]).round(4)
with open(os.path.join(args.out_dir, "results.md"), "w") as f:
    f.write(pivot.to_markdown() if hasattr(pivot, "to_markdown") else pivot.to_string())
print("\n", pivot)

# ---- confusion matrices (one figure per model, one panel per condition)
for name in args.models:
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, cond in zip(axes, perturbations):
        ConfusionMatrixDisplay(cms[(name, cond)],
                               display_labels=["REAL", "FAKE"]).plot(
            ax=ax, colorbar=False, values_format="d")
        ax.set_title(f"{name} - {cond}")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"{name}_confusion.png"), dpi=150)
    plt.close()
print("Saved outputs to", args.out_dir)

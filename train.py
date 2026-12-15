"""Train one model. Examples:
    python train.py --model cnn --epochs 10
    python train.py --model resnet18 --epochs 4 --lr 1e-4
    python train.py --model cnn --epochs 1 --train-subset 2000   # smoke test
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from common import build_model, get_device, make_loaders, set_seed

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["cnn", "resnet18"], required=True)
p.add_argument("--data-dir", default="data/cifake")
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--lr", type=float, default=None,
               help="default: 1e-3 for cnn, 1e-4 for resnet18")
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--train-subset", type=int, default=None,
               help="use only N training images (faster)")
p.add_argument("--out-dir", default="checkpoints")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

lr = args.lr or (1e-3 if args.model == "cnn" else 1e-4)
set_seed(args.seed)
device = get_device()
os.makedirs(args.out_dir, exist_ok=True)

train_loader, val_loader, info = make_loaders(
    args.data_dir, args.model, args.batch_size, args.train_subset, seed=args.seed)
print(f"Device: {device} | train={info['train']} val={info['val']} | lr={lr}")

model = build_model(args.model).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


def run_epoch(loader, train):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += ((logits > 0).float() == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val = float("inf")
ckpt_path = os.path.join(args.out_dir, f"{args.model}_best.pt")

for epoch in range(1, args.epochs + 1):
    tl, ta = run_epoch(train_loader, True)
    vl, va = run_epoch(val_loader, False)
    for k, v in zip(history, (tl, vl, ta, va)):
        history[k].append(v)
    flag = ""
    if vl < best_val:
        best_val = vl
        torch.save(model.state_dict(), ckpt_path)
        flag = "  <- saved best"
    print(f"Epoch {epoch}/{args.epochs}  train loss {tl:.4f} acc {ta:.4f} | "
          f"val loss {vl:.4f} acc {va:.4f}{flag}")

with open(os.path.join(args.out_dir, f"{args.model}_history.json"), "w") as f:
    json.dump({**history, "args": vars(args), "sizes": info}, f, indent=2)

# Learning curves (needed for the report)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(history["train_loss"], label="train")
ax[0].plot(history["val_loss"], label="val")
ax[0].set(title=f"{args.model}: loss", xlabel="epoch")
ax[0].legend()
ax[1].plot(history["train_acc"], label="train")
ax[1].plot(history["val_acc"], label="val")
ax[1].set(title=f"{args.model}: accuracy", xlabel="epoch")
ax[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(args.out_dir, f"{args.model}_curves.png"), dpi=150)
print("Best checkpoint:", ckpt_path)

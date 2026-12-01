"""Train classifiers with early stopping and model checkpointing."""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn

from .common import DEVICE, IMG_SIZE, MODEL_NAMES, build_model, get_loaders, set_seed


def run_epoch(model, loader, loss_fn, opt=None):
    """One pass over the data. Trains if an optimiser is given."""
    model.train(opt is not None)
    total, y_true, y_pred = 0.0, [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(opt is not None):
            logits = model(x)
            loss = loss_fn(logits, y)
        if opt is not None:
            opt.zero_grad()
            loss.backward()
            opt.step()
        total += loss.item() * len(y)
        y_true += y.tolist()
        y_pred += logits.argmax(1).tolist()
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"loss": total / len(y_true), "accuracy": accuracy_score(y_true, y_pred),
            "precision": p, "recall": r, "f1": f1}


def plot_history(history, path, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["accuracy", "loss"]):
        for split in ["train", "valid"]:
            ax.plot(range(1, len(history) + 1), [h[split][key] for h in history], label=split)
        ax.set(title=f"{name}: {key}", xlabel="epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_model(name, loaders, classes, args):
    set_seed(args.seed)
    model = build_model(name, len(classes), weights=not args.no_pretrained).to(DEVICE)
    transfer = name != "custom_cnn"

    # Class weights handle imbalance.
    counts = torch.bincount(torch.tensor(loaders["train"].dataset.targets), minlength=len(classes))
    weights = counts.sum() / (len(classes) * counts.float())
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(DEVICE))

    def new_optimiser(lr):
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=lr, weight_decay=1e-4)

    # Transfer learning stage 1: train the head only. Stage 2: fine-tune everything.
    warmup = args.warmup if transfer else 0
    if warmup:
        model.freeze(True)
    opt = new_optimiser(1e-3)

    ckpt = Path(args.models) / f"{name}.pth"
    best_loss, wait, history, start = float("inf"), 0, [], time.time()
    for epoch in range(args.epochs):
        if warmup and epoch == warmup:
            model.freeze(False)
            opt, wait = new_optimiser(1e-5 if name == "resnet50" else 5e-5), 0
        tr = run_epoch(model, loaders["train"], loss_fn, opt)
        va = run_epoch(model, loaders["valid"], loss_fn)
        history.append({"train": tr, "valid": va})
        print(f"[{name}] epoch {epoch + 1}/{args.epochs} "
              f"train_loss={tr['loss']:.4f} train_acc={tr['accuracy']:.4f} "
              f"val_loss={va['loss']:.4f} val_acc={va['accuracy']:.4f} val_f1={va['f1']:.4f}")
        if va["loss"] < best_loss:  # ModelCheckpoint
            best_loss, wait = va["loss"], 0
            torch.save({"name": name, "classes": classes, "img_size": IMG_SIZE,
                        "state_dict": model.state_dict(), "valid": va, "epoch": epoch + 1}, ckpt)
        else:  # EarlyStopping
            wait += 1
            if wait >= args.patience and epoch >= warmup:
                print(f"[{name}] early stopping")
                break

    if not ckpt.exists() or not history:
        raise RuntimeError(f"{name}: no checkpoint saved (check epochs and loss values)")
    seconds = time.time() - start
    plot_history(history, Path(args.out) / f"{name}_curves.png", name)
    with open(Path(args.out) / f"{name}_history.json", "w") as f:
        json.dump({"history": history, "train_seconds": seconds}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="all", choices=MODEL_NAMES + ["all"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=3, help="head-only epochs for transfer learning")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="only for quick offline tests")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    Path(args.models).mkdir(parents=True, exist_ok=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    loaders, classes = get_loaders(args.data, args.batch, args.workers)
    print("Device:", DEVICE, "| Classes:", classes)
    for name in MODEL_NAMES if args.model == "all" else [args.model]:
        train_model(name, loaders, classes, args)


if __name__ == "__main__":
    main()

"""Test every saved model, write reports and pick the best one.

The best model is chosen on VALIDATION F1, so the test score stays an unbiased estimate.
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)

from .common import DEVICE, MODEL_NAMES, build_model, get_loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out, mdir = Path(args.out), Path(args.models)
    out.mkdir(parents=True, exist_ok=True)
    loaders, classes = get_loaders(args.data, workers=args.workers)
    labels = list(range(len(classes)))

    rows = []
    for name in MODEL_NAMES:
        path = mdir / f"{name}.pth"
        if not path.exists():
            continue
        ck = torch.load(path, map_location=DEVICE, weights_only=True)
        if ck["classes"] != classes:
            raise ValueError(f"{name} was trained on {ck['classes']}, data has {classes}")
        model = build_model(name, len(classes), weights=False)
        model.load_state_dict(ck["state_dict"])
        model.to(DEVICE).eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in loaders["test"]:
                y_pred += model(x.to(DEVICE)).argmax(1).tolist()
                y_true += y.tolist()

        report = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                       digits=4, zero_division=0)
        print(f"\n== {name} ==\n{report}")
        (out / f"{name}_report.txt").write_text(report)
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels,
                                                display_labels=classes, cmap="Blues")
        plt.title(name)
        plt.tight_layout()
        plt.savefig(out / f"{name}_confusion.png", dpi=150)
        plt.close()

        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro",
                                                      zero_division=0)
        hist_file = out / f"{name}_history.json"
        hist = json.loads(hist_file.read_text()) if hist_file.exists() else {}
        best = hist["history"][ck["epoch"] - 1] if hist else None
        rows.append({
            "model": name,
            "val_f1": ck["valid"]["f1"],
            "test_accuracy": accuracy_score(y_true, y_pred),
            "test_precision": p, "test_recall": r, "test_f1": f1,
            "train_val_acc_gap": best["train"]["accuracy"] - best["valid"]["accuracy"] if best else None,
            "train_minutes": hist["train_seconds"] / 60 if hist else None,
            "size_mb": path.stat().st_size / 1e6,
        })
    if not rows:
        raise SystemExit("No trained models found. Run training first.")

    df = pd.DataFrame(rows).sort_values("val_f1", ascending=False).round(4)
    df.to_csv(out / "model_comparison.csv", index=False)
    winner = df.iloc[0]["model"]
    shutil.copy(mdir / f"{winner}.pth", mdir / "best_model.pth")

    cols = list(df.columns)
    md = ["# Model comparison", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    md += ["", f"**Selected for deployment:** `{winner}` (highest validation F1).",
           "", "The train/validation gap indicates overfitting. Training accuracy is measured "
           "on augmented images, so the gap can be negative."]
    (out / "model_comparison.md").write_text("\n".join(md) + "\n")
    print("\n" + df.to_string(index=False), f"\nBest model: {winner}")


if __name__ == "__main__":
    main()

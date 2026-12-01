"""Dataset inspection: counts, class imbalance, corrupt files and sample images."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, bad, samples = [], [], {}
    for split in sorted(p for p in Path(args.data).iterdir() if p.is_dir()):
        for cls in sorted(p for p in split.iterdir() if p.is_dir()):
            files = sorted(f for f in cls.iterdir() if f.suffix.lower() in EXTS)
            for f in files:
                try:
                    with Image.open(f) as im:
                        im.verify()
                except Exception:
                    bad.append(str(f))
            rows.append({"split": split.name, "class": cls.name, "images": len(files)})
            if split.name.lower() == "train":
                samples[cls.name] = [f for f in files if str(f) not in bad][:5]
    if not rows:
        raise SystemExit("No images found. Expected <data>/<split>/<class>/*.jpg")

    df = pd.DataFrame(rows)
    table = df.pivot(index="split", columns="class", values="images").fillna(0).astype(int)
    print(table)
    print("Imbalance ratio (largest / smallest class):")
    print((table.max(axis=1) / table.min(axis=1).clip(lower=1)).round(2))
    print(f"Corrupt files: {len(bad)}", *bad[:20], sep="\n")
    df.to_csv(out / "class_counts.csv", index=False)

    table.plot(kind="bar", rot=0, title="Images per class")
    plt.tight_layout()
    plt.savefig(out / "class_counts.png", dpi=150)
    plt.close()

    if samples:
        fig, axes = plt.subplots(len(samples), 5, figsize=(12, 2.6 * len(samples)), squeeze=False)
        for r, (cls, files) in enumerate(samples.items()):
            for c in range(5):
                axes[r][c].axis("off")
                if c < len(files):
                    axes[r][c].imshow(Image.open(files[c]).convert("RGB"))
                    axes[r][c].set_title(cls)
        plt.tight_layout()
        plt.savefig(out / "samples.png", dpi=150)


if __name__ == "__main__":
    main()

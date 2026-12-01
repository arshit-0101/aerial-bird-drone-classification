"""YOLOv8: create data.yaml, train, validate and run inference."""
import argparse
import shutil
from pathlib import Path

import yaml


def make_yaml(root, names, out="data.yaml"):
    root = Path(root).resolve()
    cfg = {"path": str(root)}
    for key, options in {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}.items():
        for split in (p for p in root.rglob("*") if p.is_dir() and p.name.lower() in options):
            if (split / "images").is_dir():          # <split>/images
                cfg[key] = (split / "images").relative_to(root).as_posix()
                break
            if split.parent.name.lower() == "images":  # images/<split>
                cfg[key] = split.relative_to(root).as_posix()
                break
        if key not in cfg:
            raise FileNotFoundError(f"Could not find the '{key}' image folder under {root}")

    ids = set()
    for txt in root.rglob("*.txt"):
        if txt.parent.name.lower() == "labels" or "labels" in [p.lower() for p in txt.parts]:
            ids |= {int(float(l.split()[0])) for l in txt.read_text().splitlines() if l.strip()}
    if not ids:
        raise ValueError("No label files found")
    if min(ids) < 0 or max(ids) >= len(names):
        raise ValueError(f"Labels use class ids {sorted(ids)} but only names {names} were given")
    cfg["names"] = dict(enumerate(names))
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(Path(out).read_text())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("yaml")
    s.add_argument("--data", required=True)
    s.add_argument("--names", nargs="+", required=True, help="class names in id order: 0 1 ...")
    s = sub.add_parser("train")
    s.add_argument("--epochs", type=int, default=50)
    s.add_argument("--batch", type=int, default=16)
    s = sub.add_parser("val")
    s.add_argument("--split", default="test", choices=["val", "test"])
    s = sub.add_parser("predict")
    s.add_argument("--source", required=True)
    args = ap.parse_args()

    if args.cmd == "yaml":
        return make_yaml(args.data, args.names)

    from ultralytics import YOLO
    best = Path("models/yolo_best.pt")
    if args.cmd == "train":
        model = YOLO("yolov8n.pt")
        model.train(data="data.yaml", epochs=args.epochs, batch=args.batch, imgsz=640, patience=10)
        best.parent.mkdir(exist_ok=True)
        shutil.copy(model.trainer.best, best)
        print("Saved", best)
    elif args.cmd == "val":
        m = YOLO(best).val(data="data.yaml", split=args.split)
        print(f"mAP50={m.box.map50:.4f}  mAP50-95={m.box.map:.4f}")
    else:
        YOLO(best).predict(args.source, save=True, conf=0.25)


if __name__ == "__main__":
    main()

"""Write tiny synthetic datasets for all three models, so training can be tested without real data."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw


def make_detection(out: Path, n: int = 16, size: int = 320) -> Path:
    rng = np.random.default_rng(0)
    for split, count in (("train", n), ("val", n // 4), ("test", n // 4)):
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            im = Image.fromarray(rng.integers(90, 150, (size, size, 3), dtype=np.uint8))
            d, lines = ImageDraw.Draw(im), []
            w, h = int(rng.integers(40, 60)), int(rng.integers(50, 70))
            for x in range(10, size - w, w + 12):
                for y in range(10, size - h, h + 12):
                    d.rectangle([x, y, x + w, y + h], fill=(20, 30, 90), outline=(220, 220, 220))
                    lines.append(f"0 {(x + w / 2) / size:.6f} {(y + h / 2) / size:.6f} {w / size:.6f} {h / size:.6f}")
            im.save(out / "images" / split / f"s{i:03d}.jpg")
            (out / "labels" / split / f"s{i:03d}.txt").write_text("\n".join(lines) + "\n")
    data = {s: str((out / "images" / s).resolve()) for s in ("train", "val", "test")} | {"names": {0: "panel"}}
    (out / "data.yaml").write_text(yaml.safe_dump(data))
    return out / "data.yaml"


def make_classification(out: Path, n: int = 24) -> None:
    """Three easy classes: plain module, one hot cell, hot third."""
    rng, rows = np.random.default_rng(1), []
    names = ["normal", "single_cell_hotspot", "substring_bypass_diode"]
    for split, count in (("train", n), ("val", 6), ("test", 6)):
        for k, label in enumerate(names):
            for i in range(count):
                a = rng.normal(100, 8, (40, 24))
                if k == 1:
                    y, x = rng.integers(0, 34), rng.integers(0, 19)
                    a[y:y + 5, x:x + 5] += 110
                if k == 2:
                    a[:, 8 * (i % 3):8 * (i % 3) + 8] += 60
                rel = f"{split}/{label}/{i}.jpg"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(out / rel)
                rows.append({"path": rel, "label": label, "orig_label": label, "source": "synthetic", "split": split})
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "classes.json").write_text(json.dumps({"classes": names, "train_counts": {c: n for c in names},
                                                  "class_weights": {c: 1.0 for c in names}}))


def make_segmentation(out: Path, n: int = 12, size: int = 128) -> None:
    """Bright cells with a dark region, busbars, a crack line and a border, as bitmasks."""
    rng, rows = np.random.default_rng(2), []
    for split, count in (("train", n), ("val", 4), ("test", 4)):
        for kind in ("images", "masks"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            img, mask = rng.normal(170, 8, (size, size)), np.zeros((size, size), np.uint8)
            x = int(rng.integers(20, 70))
            img[70:105, x:x + 35] = 50; mask[70:105, x:x + 35] |= 2
            for b in (40, 85):
                img[:, b:b + 4] = 110; mask[:, b:b + 4] |= 4
            for t in range(60):
                img[15 + t // 2, 20 + t:23 + t] = 20; mask[15 + t // 2, 20 + t:23 + t] |= 1
            img[:6], img[-6:] = 5, 5; mask[:6] = 8; mask[-6:] = 8
            p, m = f"images/{split}/{i}.png", f"masks/{split}/{i}.png"
            Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out / p); Image.fromarray(mask).save(out / m)
            rows.append({"path": p, "mask_path": m, "source": "synthetic", "orig_source": "synthetic", "split": split})
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "classes.yaml").write_text(yaml.safe_dump({"classes": ["crack", "dark_inactive", "busbar", "non_cell"]}))


if __name__ == "__main__":
    base = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/smoke_data")
    make_detection(base)
    make_classification(base / "cls")
    make_segmentation(base / "seg")
    print(f"wrote {base}")

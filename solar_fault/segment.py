"""Stage 3: damage segmentation on electroluminescence (EL) cell images, measured by IoU.

    python -m solar_fault.segment train --config configs/segment.yaml
    python -m solar_fault.segment eval  --config configs/segment.yaml --split test
"""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.nn import functional as F

from .models import UNetResNet34, gray_to_input
from .trainer import autocast, cli, device, fit, load_config, require_ready, with_smaller_batches, write_json

REQUIRED = ("name", "data", "size", "batch", "epochs", "lr")
DAMAGE = ("crack", "dark_inactive")


def load_split(root: Path, split: str, size: int) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Grey images and bitmasks (bit k set = class k), both (N,size,size) uint8."""
    with open(root / "index.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if not rows:
        raise SystemExit(f"no {split} images listed in {root / 'index.csv'}")

    def read(r):
        with Image.open(root / r["path"].replace("\\", "/")) as im, Image.open(root / r["mask_path"].replace("\\", "/")) as m:
            return (np.asarray(im.convert("L").resize((size, size), Image.BILINEAR)),
                    np.asarray(m.resize((size, size), Image.NEAREST), dtype=np.uint8))

    with ThreadPoolExecutor(8) as ex:
        x, y = zip(*ex.map(read, rows))
    return torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(y)), rows


def decode(bits: torch.Tensor, k: int) -> torch.Tensor:
    """(N,H,W) bitmask -> (N,k,H,W) of 0/1."""
    return torch.stack([(bits >> i) & 1 for i in range(k)], 1)


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy plus Dice. Dice is pooled over the batch so thin cracks are not drowned out by background."""
    logits, target = logits.float(), target.float()
    p = logits.sigmoid()
    dims = (0, 2, 3)
    dice = 1 - (2 * (p * target).sum(dims) + 1) / ((p + target).sum(dims) + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + dice.mean()


def augment(x: torch.Tensor, y: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    r = torch.rand(4, generator=gen).tolist()
    if r[0] < 0.5:
        x, y = x.flip(2), y.flip(2)
    if r[1] < 0.5:
        x, y = x.flip(1), y.flip(1)
    if r[2] < 0.5:
        x, y = x.transpose(1, 2), y.transpose(1, 2)
    return (x.float() / 255) ** (0.7 + 0.6 * r[3]), y


def counts(model, x, y, k: int, dev, batch: int = 8) -> np.ndarray:
    """Per image and class: intersection, union, predicted pixels, true pixels. Shape (N,k,4)."""
    out = []
    ctx, _ = autocast(dev)
    with torch.no_grad(), ctx:
        for i in range(0, len(x), batch):
            p = model(gray_to_input(x[i:i + batch].to(dev))) > 0
            t = decode(y[i:i + batch].to(dev), k).bool()
            out.append(torch.stack([(p & t).sum((2, 3)), (p | t).sum((2, 3)), p.sum((2, 3)), t.sum((2, 3))], 2).cpu())
    return torch.cat(out).numpy().astype(np.int64)


def iou(c: np.ndarray, classes: list[str]) -> dict:
    """IoU per class over all pixels of the split; a class absent from both truth and prediction is left out."""
    s = c.sum(0)
    per = {n: float(s[i, 0] / s[i, 1]) for i, n in enumerate(classes) if s[i, 1] > 0}
    damage = [per[d] for d in DAMAGE if d in per]
    return {"iou": per, "miou": float(np.mean(list(per.values()))) if per else 0.0,
            "damage_miou": float(np.mean(damage)) if damage else 0.0}


def train(config: Path, runs: Path, stop_after: int = 0) -> None:
    cfg = load_config(config, REQUIRED)
    out, root = runs / cfg["name"], Path(cfg["data"])
    if (out / ".complete").exists():
        print(f"{out} is already finished, skipping")
        return
    require_ready(cfg)
    if not (root / "classes.yaml").exists():
        raise SystemExit(f"{root} not found; build the data first (run_all.sh)")
    classes, dev = yaml.safe_load((root / "classes.yaml").read_text())["classes"], device()
    k = len(classes)
    xtr, ytr, _ = load_split(root, "train", cfg["size"])
    xva, yva, _ = load_split(root, "val", cfg["size"])
    print(f"{len(xtr)} train, {len(xva)} val, classes {classes}, device {dev}", flush=True)

    def validate(model):
        m = iou(counts(model, xva, yva, k, dev), classes)
        return {"val_miou": m["miou"], "val_damage_miou": m["damage_miou"], "score": m["miou"]}

    def run(batch):
        def batches(epoch):
            gen = torch.Generator().manual_seed(cfg.get("seed", 0) * 1000 + epoch)
            order = torch.randperm(len(xtr), generator=gen)
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]
                if len(idx) > 1:  # batch norm needs at least two images
                    x, y = augment(xtr[idx].to(dev), ytr[idx].to(dev), gen)
                    yield gray_to_input(x), decode(y, k)

        torch.manual_seed(cfg.get("seed", 0))
        model = UNetResNet34(k, cfg.get("pretrained", True) and not (out / "last.pt").exists())
        return fit(out, model, {"classes": classes, "size": cfg["size"]}, batches, loss_fn, validate, cfg, stop_after)

    with_smaller_batches(run, cfg["batch"])


def load_trained(path: Path, dev=None) -> tuple[torch.nn.Module, dict]:
    dev = dev or device()
    s = torch.load(path, map_location=dev, weights_only=True)
    model = UNetResNet34(len(s["classes"]))
    model.load_state_dict(s.pop("model"))
    return model.to(dev).eval(), s


def evaluate(config: Path, runs: Path, split: str) -> dict:
    cfg = load_config(config, REQUIRED)
    out, dev = runs / cfg["name"], device()
    model, meta = load_trained(out / "best.pt", dev)
    classes = meta["classes"]
    x, y, rows = load_split(Path(cfg["data"]), split, meta["size"])
    c = counts(model, x, y, len(classes), dev)
    area = c[:, :, 2:] / meta["size"] ** 2
    result = {"split": split, "images": len(x), "classes": classes, **iou(c, classes),
              "mean_area_error": {n: float(np.abs(area[:, i, 0] - area[:, i, 1]).mean()) for i, n in enumerate(classes)},
              "by_source": {}}
    for src in sorted({r["orig_source"] for r in rows}):
        sel = np.array([r["orig_source"] == src for r in rows])
        result["by_source"][src] = {"images": int(sel.sum()), **iou(c[sel], classes)}
    write_json(result, out / f"metrics_{split}.json")
    print(f"{split}: mIoU {result['miou']:.4f}, damage mIoU {result['damage_miou']:.4f} on {len(x)} images")
    for n, v in result["iou"].items():
        print(f"  {n:16s} IoU {v:.3f}")
    return result


if __name__ == "__main__":
    cli(__doc__, train, evaluate)

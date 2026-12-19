"""Stage 2: thermal fault classification, measured by macro F1.

    python -m solar_fault.classify train --config configs/classify.yaml
    python -m solar_fault.classify eval  --config configs/classify.yaml --split test
"""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .models import build_classifier, gray_to_input
from .trainer import autocast, cli, device, fit, load_config, require_ready, with_smaller_batches, write_json

REQUIRED = ("name", "arch", "data", "size", "batch", "epochs", "lr")


def prepare(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Grey, upright (modules are taller than wide in the training data), resized to (height, width)."""
    g = img.convert("L")
    if g.width > g.height:
        g = g.transpose(Image.ROTATE_90)
    return np.asarray(g.resize((size[1], size[0]), Image.BICUBIC), dtype=np.uint8)


def load_split(root: Path, split: str, classes: list[str], size) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    with open(root / "index.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split and r["label"] in classes]
    if not rows:
        raise SystemExit(f"no {split} images listed in {root / 'index.csv'}")

    def read(r):
        with Image.open(root / r["path"].replace("\\", "/")) as im:
            return prepare(im, size)

    with ThreadPoolExecutor(8) as ex:
        x = np.stack(list(ex.map(read, rows)))
    return torch.from_numpy(x), torch.tensor([classes.index(r["label"]) for r in rows]), rows


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Flips plus small contrast, brightness and noise changes. x is (N,H,W), 0-1."""
    n = len(x)
    r = torch.rand(n, 4, generator=gen, device=x.device)
    x = torch.where((r[:, 0] < 0.5).view(-1, 1, 1), x.flip(2), x)
    x = torch.where((r[:, 1] < 0.5).view(-1, 1, 1), x.flip(1), x)
    mean = x.mean((1, 2), keepdim=True)
    x = (x - mean) * (0.8 + 0.4 * r[:, 2]).view(-1, 1, 1) + mean + (0.2 * r[:, 3] - 0.1).view(-1, 1, 1)
    return (x + 0.01 * torch.randn(x.shape, generator=gen, device=x.device)).clamp(0, 1)


def scores(conf: np.ndarray, classes: list[str]) -> dict:
    """Metrics from a confusion matrix (rows = true, columns = predicted)."""
    tp, true, pred = np.diag(conf).astype(float), conf.sum(1), conf.sum(0)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=p + r > 0)
    present = true > 0
    return {"macro_f1": float(f1[present].mean()), "accuracy": float(tp.sum() / conf.sum()),
            "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "images": int(true[i])}
                          for i, c in enumerate(classes)},
            "confusion": conf.tolist()}


def confusion(y: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def predict(model, x: torch.Tensor, dev, batch: int = 512) -> torch.Tensor:
    """Class probabilities for a (N,H,W) uint8 tensor."""
    out = []
    ctx, _ = autocast(dev)
    with torch.no_grad(), ctx:
        for i in range(0, len(x), batch):
            out.append(model(gray_to_input(x[i:i + batch].to(dev))).float().softmax(1).cpu())
    return torch.cat(out)


def train(config: Path, runs: Path, stop_after: int = 0) -> None:
    cfg = load_config(config, REQUIRED)
    out, root = runs / cfg["name"], Path(cfg["data"])
    if (out / ".complete").exists():
        print(f"{out} is already finished, skipping")
        return
    require_ready(cfg)
    if not (root / "classes.json").exists():
        raise SystemExit(f"{root} not found; build the data first (run_all.sh)")
    info = json.loads((root / "classes.json").read_text())
    classes, dev = info["classes"], device()
    print(f"loading images from {root}", flush=True)
    xtr, ytr, _ = load_split(root, "train", classes, cfg["size"])
    xva, yva, _ = load_split(root, "val", classes, cfg["size"])
    print(f"{len(xtr)} train, {len(xva)} val, {len(classes)} classes, device {dev}", flush=True)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    w = torch.tensor([info["class_weights"][c] for c in classes]) ** cfg.get("weight_power", 0.5)
    loss_fn = torch.nn.CrossEntropyLoss(weight=(w / w.mean()).to(dev), label_smoothing=cfg.get("label_smoothing", 0.1))

    def validate(model):
        prob = predict(model, xva, dev)
        m = scores(confusion(yva.numpy(), prob.argmax(1).numpy(), len(classes)), classes)
        return {"val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"], "score": m["macro_f1"]}

    def run(batch):
        def batches(epoch):
            gen = torch.Generator(dev).manual_seed(cfg.get("seed", 0) * 1000 + epoch)
            order = torch.randperm(len(xtr), generator=gen, device=dev)
            for i in range(0, len(order) - 1, batch):
                idx = order[i:i + batch]
                if len(idx) > 1:
                    yield gray_to_input(augment(xtr[idx].float() / 255, gen)), ytr[idx]

        torch.manual_seed(cfg.get("seed", 0))
        model = build_classifier(cfg["arch"], len(classes), cfg.get("pretrained", True) and not (out / "last.pt").exists())
        meta = {"arch": cfg["arch"], "classes": classes, "size": list(cfg["size"])}
        return fit(out, model, meta, batches, loss_fn, validate, cfg, stop_after)

    with_smaller_batches(run, cfg["batch"])


def load_trained(path: Path, dev=None) -> tuple[torch.nn.Module, dict]:
    dev = dev or device()
    s = torch.load(path, map_location=dev, weights_only=True)
    model = build_classifier(s["arch"], len(s["classes"]))
    model.load_state_dict(s.pop("model"))
    return model.to(dev).eval(), s


def evaluate(config: Path, runs: Path, split: str) -> dict:
    cfg = load_config(config, REQUIRED)
    out, dev = runs / cfg["name"], device()
    model, meta = load_trained(out / "best.pt", dev)
    classes = meta["classes"]
    x, y, rows = load_split(Path(cfg["data"]), split, classes, meta["size"])
    prob = predict(model, x, dev)
    pred, y = prob.argmax(1).numpy(), y.numpy()
    result = {"split": split, "images": len(y), "classes": classes, **scores(confusion(y, pred, len(classes)), classes)}
    result["by_source"] = {}
    for src in sorted({r["source"] for r in rows}):
        k = np.array([r["source"] == src for r in rows])
        m = scores(confusion(y[k], pred[k], len(classes)), classes)
        result["by_source"][src] = {"images": int(k.sum()), "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}
    write_json(result, out / f"metrics_{split}.json")
    with open(out / f"predictions_{split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "source", "true", "predicted", "confidence"])
        for r, t, p, q in zip(rows, y, pred, prob.max(1).values.tolist()):
            w.writerow([r["path"], r["source"], classes[t], classes[p], f"{q:.4f}"])
    print(f"{split}: macro F1 {result['macro_f1']:.4f}, accuracy {result['accuracy']:.4f} on {len(y)} images")
    for c, m in result["per_class"].items():
        print(f"  {c:24s} F1 {m['f1']:.3f}  precision {m['precision']:.3f}  recall {m['recall']:.3f}  ({m['images']})")
    return result


if __name__ == "__main__":
    cli(__doc__, train, evaluate)

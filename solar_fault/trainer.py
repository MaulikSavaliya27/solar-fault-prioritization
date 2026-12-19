"""Training loop shared by stages 2 and 3: mixed precision, early stopping, and resume that survives a kill.

Files in runs/<name>/: last.pt (full state, to resume), best.pt (weights + metadata, to use),
history.csv (one row per epoch), .complete (training finished).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

import torch
import yaml

STOPPED = 75  # exit code of a deliberate early stop (--stop-after)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


NOT_READY = 78  # exit code when the data is incomplete: retrying the job would not help


def require_ready(cfg: dict) -> None:
    """Stop unless run_all.sh has marked this model's dataset as complete."""
    if cfg.get("needs") and not Path(cfg["needs"]).exists():
        print(f"{cfg['name']}: its dataset is not complete yet ({cfg['needs']} is missing). "
              f"See the end of the prepare_data log, then run slurm/run_everything.sh again.", flush=True)
        raise SystemExit(NOT_READY)


def load_config(path: Path, required: tuple[str, ...]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    missing = [k for k in required if k not in cfg]
    if missing:
        raise SystemExit(f"{path}: missing {missing}")
    return cfg


def save_atomic(obj, path: Path) -> None:
    """Write to a temporary file first, so a kill in the middle never leaves a broken checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2))


def autocast(dev: torch.device):
    bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.autocast(dev.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=dev.type == "cuda"), bf16


def lr_factor(epoch: int, epochs: int, warmup: int) -> float:
    if epoch < warmup:
        return (epoch + 1) / (warmup + 1)
    t = (epoch - warmup) / max(1, epochs - warmup)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def fit(out: Path, model: torch.nn.Module, meta: dict, batches, loss_fn, validate, cfg: dict, stop_after: int = 0) -> Path:
    """batches(epoch) yields (x, y) on the device; validate(model) returns a dict with 'score' (higher is better)."""
    out.mkdir(parents=True, exist_ok=True)
    best_path, last_path, done = out / "best.pt", out / "last.pt", out / ".complete"
    dev = device()
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.05))
    ctx, bf16 = autocast(dev)
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda" and not bf16)
    start, best, best_epoch, history = 0, -1.0, -1, []
    if last_path.exists():
        s = torch.load(last_path, map_location=dev, weights_only=True)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        start, best, best_epoch, history = s["epoch"] + 1, s["best"], s["best_epoch"], s["history"]
        print(f"resuming {out.name} at epoch {start + 1}", flush=True)
    for epoch in range(start, cfg["epochs"]):
        if epoch - 1 - best_epoch >= cfg.get("patience", 10**9):
            print(f"no improvement for {cfg['patience']} epochs, stopping", flush=True)
            break
        t0 = time.time()
        lr = cfg["lr"] * lr_factor(epoch, cfg["epochs"], cfg.get("warmup_epochs", 2))
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        total, n = 0.0, 0
        for x, y in batches(epoch):
            opt.zero_grad(set_to_none=True)
            with ctx:
                loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {loss.item()} in epoch {epoch + 1}; lower the learning rate")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            total += loss.item() * len(x); n += len(x)
        model.eval()
        with torch.no_grad(), ctx:
            val = validate(model)
        row = {"epoch": epoch + 1, "train_loss": total / max(n, 1), **val, "lr": lr, "seconds": round(time.time() - t0, 1)}
        history.append(row)
        if val["score"] > best:
            best, best_epoch = val["score"], epoch
            save_atomic({"model": model.state_dict(), "epoch": epoch + 1, **meta}, best_path)
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                     "best": best, "best_epoch": best_epoch, "history": history}, last_path)
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
        print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        if stop_after and epoch + 1 >= stop_after:
            print(f"stopping on purpose after epoch {epoch + 1}", flush=True)
            raise SystemExit(STOPPED)
    done.touch()
    print(f"finished {out.name}: best score {best:.4f} at epoch {best_epoch + 1}")
    return best_path


def with_smaller_batches(run, batch: int):
    """Call run(batch); on GPU out-of-memory, halve the batch and continue from the last checkpoint."""
    import gc

    while True:
        try:
            return run(batch)
        except torch.OutOfMemoryError:
            if batch <= 1:
                raise
        batch //= 2
        gc.collect(); torch.cuda.empty_cache()
        print(f"GPU out of memory: continuing with batch size {batch}", flush=True)


def cli(doc: str, train, evaluate) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "eval"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--stop-after", type=int, default=0, help="exit after N epochs, to test resuming")
    a = ap.parse_args()
    if a.command == "train":
        train(a.config, a.runs, a.stop_after)
    else:
        evaluate(a.config, a.runs, a.split)

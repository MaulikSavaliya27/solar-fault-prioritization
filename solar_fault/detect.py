"""Stage 1: panel detection (YOLO). Train with automatic resume, then evaluate mAP.

    python -m solar_fault.detect train --config configs/detect_rgb.yaml
    python -m solar_fault.detect eval  --config configs/detect_rgb.yaml --split test

Running `train` again continues from the last checkpoint; a finished run is skipped.
Only best.pt and last.pt are kept.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import yaml

from .trainer import STOPPED, require_ready, with_smaller_batches

CITY = {"004": "cross_city", "005": "cross_city", "006": "cross_city", "031": "cross_city"}  # the rest: Ningbo


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    for key in ("name", "model", "data", "train"):
        if key not in cfg:
            raise SystemExit(f"{path}: missing '{key}'")
    return cfg


def run_dir(cfg: dict, runs: Path) -> Path:
    return (runs / cfg["name"]).resolve()


def restore_checkpoint(last: Path) -> None:
    """Replace last.pt with its backup if it cannot be read."""
    import torch

    bak = last.with_name("last.bak")
    if not bak.exists():
        return
    try:
        torch.load(last, map_location="cpu", weights_only=False)  # our own file
    except Exception as e:
        print(f"last.pt is damaged ({type(e).__name__}), using the backup", flush=True)
        shutil.copyfile(bak, last)


def train(cfg: dict, runs: Path, stop_after: int = 0) -> Path:
    from ultralytics import YOLO

    out = run_dir(cfg, runs)
    best, last = out / "weights" / "best.pt", out / "weights" / "last.pt"
    if (out / ".complete").exists():
        print(f"{out} is already finished, skipping")
        return best
    require_ready(cfg)
    if not Path(cfg["data"]).exists():
        raise SystemExit(f"{cfg['data']} not found; build the data first (run_all.sh)")
    restore_checkpoint(last)
    if not last.exists() and cfg["model"].startswith("runs/"):  # fine-tuning from an earlier stage
        base = runs / Path(cfg["model"]).relative_to("runs")
        if not (base.parent.parent / ".complete").exists():
            raise SystemExit(f"{base} is missing or its run has not finished; train that stage first")
        cfg = {**cfg, "model": str(base)}
    args = {"workers": int(os.environ.get("SLURM_CPUS_PER_TASK", 4)), **cfg["train"]}

    def run(batch):
        resume = last.exists()
        print(f"{'resuming ' + str(last) if resume else 'starting from ' + cfg['model']}", flush=True)
        model = YOLO(str(last) if resume else cfg["model"])

        def saved(trainer):
            tmp = last.with_name("last.bak.tmp")  # second copy, in case a kill interrupts the next save
            shutil.copyfile(last, tmp)
            os.replace(tmp, last.with_name("last.bak"))
            if stop_after and trainer.epoch + 1 >= stop_after:
                print(f"stopping on purpose after epoch {trainer.epoch + 1}", flush=True)
                os._exit(STOPPED)
        model.add_callback("on_model_save", saved)
        if resume:
            model.train(resume=True, workers=args["workers"], batch=batch)
        else:
            model.train(data=cfg["data"], project=str(out.parent), name=out.name, exist_ok=True, save_period=-1,
                        **{**args, "batch": batch})

    with_smaller_batches(run, args.get("batch", 16))
    last.with_name("last.bak").unlink(missing_ok=True)
    (out / ".complete").touch()
    return best


def eval_groups(data: dict, split: str) -> dict[str, list[str]]:
    """Image lists: 'all', plus within-city and cross-city for PVIS-10K test stations."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    folders = data[split] if isinstance(data[split], list) else [data[split]]
    images = sorted(str(p) for d in folders for p in Path(d).rglob("*") if p.suffix.lower() in exts)
    groups = {"all": images}
    if split == "test":
        for p in images:
            m = re.match(r"pvis10k__PVDataset_test_(\w+?)__", Path(p).name)
            if m:
                groups.setdefault("pvis_" + CITY.get(m[1], "within_city"), []).append(p)
    return groups


def evaluate(cfg: dict, runs: Path, split: str) -> dict:
    from ultralytics import YOLO

    out = run_dir(cfg, runs)
    data = yaml.safe_load(Path(cfg["data"]).read_text())
    results = {}
    for group, images in eval_groups(data, split).items():
        if not images:
            raise SystemExit(f"no {split} images in {cfg['data']}")
        lst, yml = out / f"eval_{split}_{group}.txt", out / f"eval_{split}_{group}.yaml"
        lst.write_text("\n".join(images) + "\n")
        yml.write_text(yaml.safe_dump({"train": str(lst), "val": str(lst), "names": data["names"]}))
        keep = {k: cfg["train"][k] for k in ("imgsz", "max_det", "device") if k in cfg["train"]}
        m = YOLO(str(out / "weights" / "best.pt")).val(
            data=str(yml), split="val", batch=cfg.get("eval_batch", 4), plots=False,
            project=str(out), name=f"eval_{split}_{group}", exist_ok=True, **keep)
        results[group] = {"images": len(images), "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                          "precision": float(m.box.mp), "recall": float(m.box.mr)}
    (out / f"metrics_{split}.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "eval"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--stop-after", type=int, default=0, help="exit after N epochs, to test resuming")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.command == "train":
        train(cfg, a.runs, a.stop_after)
    else:
        evaluate(cfg, a.runs, a.split)


if __name__ == "__main__":
    main()

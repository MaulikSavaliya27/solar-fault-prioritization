"""One image in, ranked fault list out. Used by the web app and the notebook.

Modes: thermal_field (drone thermal photo), thermal_module (one module), el_cell (one EL cell image),
rgb (panel locations only: there is no RGB fault model).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from . import classify, segment
from .models import gray_to_input
from .score import CONFIGS, load_rules, priority, worsening

MODES = {"thermal_field": ("det_thermal", "classifier"), "thermal_module": ("classifier",),
         "el_cell": ("segmenter",), "rgb": ("det_rgb",)}
FILES = {"det_rgb": "det_rgb.pt", "det_thermal": "det_thermal.pt", "classifier": "classifier.pt", "segmenter": "segmenter.pt"}
MIN_EL_SHARE = 0.002  # ignore predicted damage covering less than 0.2 % of the cell


class Pipeline:
    def __init__(self, models: Path, dev: torch.device | None = None):
        self.dir, self.dev = Path(models), dev or torch.device("cpu")
        self.rules = load_rules()
        self.advice = yaml.safe_load((CONFIGS / "advice.yaml").read_text())
        manual = self.dir / "manual_advice.json"  # written by solar_fault.manuals; the web app works without it
        self.manual = json.loads(manual.read_text(encoding="utf-8"))["faults"] if manual.exists() else {}
        self.loaded, self.lock = {}, threading.Lock()

    def available(self) -> dict[str, bool]:
        return {m: all((self.dir / FILES[k]).exists() for k in need) for m, need in MODES.items()}

    def _get(self, key: str):
        if key not in self.loaded:
            path = self.dir / FILES[key]
            if not path.exists():
                raise FileNotFoundError(f"model file {path.name} is missing")
            if key.startswith("det"):
                from ultralytics import YOLO
                self.loaded[key] = YOLO(str(path))
            else:
                self.loaded[key] = (classify if key == "classifier" else segment).load_trained(path, self.dev)
        return self.loaded[key]

    def _finding(self, n: int, box, fault: str, confidence: float, area: float | None) -> dict:
        f = {"id": n, "box": [round(float(v), 1) for v in box], "fault": fault, "confidence": round(float(confidence), 3),
             **priority(fault, area, self.rules)}
        f["needs_review"] = f["confidence"] < self.rules["review_below_confidence"]
        f["advice"] = self.advice[fault]
        if fault in self.manual:
            f["manual_advice"] = self.manual[fault]
        return f

    def _detect(self, key: str, img: Image.Image, imgsz: int, max_det: int) -> np.ndarray:
        r = self._get(key).predict(img.convert("RGB"), imgsz=imgsz, max_det=max_det, conf=0.25, verbose=False,
                                   device=str(self.dev))[0]
        return torch.cat([r.boxes.xyxy, r.boxes.conf[:, None]], 1).cpu().numpy()

    def _classify(self, img: Image.Image, boxes) -> list[dict]:
        model, meta = self._get("classifier")
        x = torch.from_numpy(np.stack([classify.prepare(img.crop([int(round(v)) for v in b[:4]]), meta["size"]) for b in boxes]))
        conf, idx = classify.predict(model, x, self.dev, 64).max(1)
        return [self._finding(i + 1, b[:4], meta["classes"][k], c, None)
                for i, (b, k, c) in enumerate(zip(boxes, idx.tolist(), conf.tolist()))]

    def _segment(self, img: Image.Image) -> list[dict]:
        model, meta = self._get("segmenter")
        size, classes = meta["size"], meta["classes"]
        x = torch.from_numpy(np.asarray(img.convert("L").resize((size, size), Image.BILINEAR)).copy())[None]
        with torch.no_grad():
            prob = model(gray_to_input(x.to(self.dev)))[0].float().sigmoid().cpu().numpy()
        on = {c: prob[i] > cut for i, (c, cut) in enumerate(zip(classes, meta.get("cuts") or [0.5] * len(classes)))}
        cell = ~(on["non_cell"] | on["busbar"])
        out = []
        for c in segment.DAMAGE:
            m = on[c] & cell
            if m.sum() < MIN_EL_SHARE * max(cell.sum(), 1):
                continue
            # cracks are thin lines, so their area is the share of 16x16 blocks they cross
            g = size // 16
            area = m.reshape(g, 16, g, 16).any((1, 3)).mean() if c == "crack" else m.sum() / cell.sum()
            ys, xs = np.nonzero(m)
            sx, sy = img.width / size, img.height / size
            box = (xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy)
            out.append(self._finding(len(out) + 1, box, c, prob[classes.index(c)][m].mean(), float(area)))
        return out

    def analyze(self, img: Image.Image, mode: str, previous: dict | None = None, days: float | None = None) -> dict:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        with self.lock:  # one request at a time keeps memory use predictable on a small server
            notes = []
            full = [(0, 0, img.width, img.height, 1.0)]
            if mode == "rgb":
                boxes = self._detect("det_rgb", img, 1280, 3000)
                found, panels = [], boxes
                notes.append("RGB photos: panels are located only. There is no RGB fault model yet.")
            elif mode == "thermal_field":
                panels = self._detect("det_thermal", img, 640, 1000)
                found = self._classify(img, panels) if len(panels) else []
            elif mode == "thermal_module":
                panels, found = full, self._classify(img, full)
            else:
                panels, found = full, self._segment(img)
        if previous is not None:
            self._compare(found, previous, mode, (img.width, img.height), days or 365, notes)
        faults = sorted((f for f in found if f["fault"] != "normal"), key=lambda f: (-f["score"], -f["confidence"], f["id"]))
        for rank, f in enumerate(faults, 1):
            f["rank"] = rank
        if not len(panels):
            notes.append("No panels were found in this image.")
        return {"mode": mode, "width": img.width, "height": img.height, "panels": len(panels), "faults": faults,
                "panel_boxes": [[round(float(v), 1) for v in b[:4]] for b in panels], "notes": notes}

    def _compare(self, found, previous, mode, size, days, notes) -> None:
        """Match faults with an earlier report of the same view by box overlap, then re-score them."""
        if previous.get("mode") != mode or (previous.get("width"), previous.get("height")) != size:
            raise ValueError("the earlier report is for another image type or image size")
        old_panels, old_faults = previous["panel_boxes"], previous["faults"]
        matched = 0
        for f in found:
            if f["fault"] == "normal":
                continue
            same = [(box_iou(f["box"], o["box"]), o) for o in old_faults if mode != "el_cell" or o["fault"] == f["fault"]]
            best = max(same, key=lambda t: t[0], default=(0, None))
            if best[0] >= 0.3 or (mode == "el_cell" and best[1]):
                prev = (best[1]["fault"], float(best[1]["area"]))
            elif mode == "el_cell" or any(box_iou(f["box"], b) >= 0.3 for b in old_panels):
                prev = ("normal", 0.0)  # the panel was seen before, without this fault
            else:
                continue
            matched += 1
            f.update(priority(f["fault"], f["area"], self.rules, worsening(prev, (f["fault"], f["area"]), days, self.rules)))
            f["previous"] = prev[0]
        notes.append(f"Compared with the earlier report: {matched} faults matched. This needs the same camera position both times.")


def box_iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def export(runs: Path, out: Path) -> None:
    """Collect the trained weights in one folder, ready to copy to the web server."""
    import shutil

    out.mkdir(parents=True, exist_ok=True)
    src = {"det_rgb": "det_rgb/weights/best.pt", "det_thermal": "det_thermal/weights/best.pt",
           "classifier": "cls_convnext/best.pt", "segmenter": "seg_unet/best.pt"}
    info = {}
    for key, rel in src.items():
        run = runs / rel.split("/")[0]
        if not (run / ".complete").exists():
            print(f"  {key}: not trained yet, skipped")
            continue
        shutil.copyfile(runs / rel, out / FILES[key])
        m = run / "metrics_test.json"
        info[key] = json.loads(m.read_text()) if m.exists() else None
        print(f"  {key}: {(out / FILES[key]).stat().st_size / 1e6:.0f} MB")
    advice = runs / "manuals/advice.json"
    if advice.exists():
        shutil.copyfile(advice, out / "manual_advice.json")
        print("  manual_advice: copied")
    (out / "metrics.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    import sys
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "runs"), Path(sys.argv[2] if len(sys.argv) > 2 else "models"))

"""One image in, ranked fault list out. Used by the web app and the notebook.

Modes: thermal_field (drone thermal photo), thermal_module (one module), el_cell (one EL cell image),
rgb (panel locations only: there is no RGB fault model).
"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from . import classify, field, segment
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
        # the corrected version; the raw output of the language model (runs/manuals/advice.json) is never shown on the website
        self.manual = json.loads((CONFIGS / "manual_advice.json").read_text(encoding="utf-8"))["faults"]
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

    def _probabilities(self, crops: list[Image.Image]) -> tuple[np.ndarray, list[str]]:
        model, meta = self._get("classifier")
        x = torch.from_numpy(np.stack([classify.prepare(c, meta["size"]) for c in crops]))
        return classify.predict(model, x, self.dev, 64).numpy(), meta["classes"]

    def _name(self, n: int, box, p: np.ndarray, classes: list[str]) -> dict:
        f = self._finding(n, box, classes[int(p.argmax())], p.max(), None)
        f["guesses"] = [{"fault": classes[i], "confidence": round(float(p[i]), 3)} for i in np.argsort(-p)[:3]]
        return f

    def _field_faults(self, img: Image.Image, boxes: np.ndarray, notes: list[str]) -> tuple[list[dict], list[str]]:
        """Faults of the panels in a field photo, and the state of every panel: ok, fault or cut_off."""
        use = np.flatnonzero(field.whole(boxes, img.width, img.height))
        state = np.full(len(boxes), "cut_off", dtype=object)
        if len(boxes) > len(use):
            notes.append(f"{len(boxes) - len(use)} boxes were not judged: the panel is cut off at the edge of the photo, or it has a second box.")
        if not len(use):
            return [], state.tolist()
        crops = field.upright(img, boxes)[0]
        crops = [crops[i] for i in use]
        if len(use) >= field.MIN_PANELS:
            spot, level = field.compare(crops)
            odd = (spot > field.SPOT) | (level > field.LEVEL)
            notes.append("Each panel is compared with the others in the photo, so a problem that all panels share is not found.")
        else:
            spot = level = np.full(len(use), np.inf)
            odd = np.ones(len(use), bool)
            notes.append(f"Fewer than {field.MIN_PANELS} whole panels: they cannot be compared with each other, so these results are less reliable.")
        state[use] = "ok"
        found = []
        if odd.any():
            prob, classes = self._probabilities([c for c, o in zip(crops, odd) if o])
            compared = len(use) >= field.MIN_PANELS
            for i, lv, p in zip(use[odd], level[odd], prob):
                if compared:  # it differs, so it is not normal; an offline module is warm as a whole, not in one spot
                    drop = {"normal"} if lv > field.LEVEL else {"normal", "module_offline"}
                    keep = p * np.array([c not in drop for c in classes])
                    p = keep / keep.sum() if keep.sum() > 0 else p
                f = self._name(int(i) + 1, boxes[i, :4], p, classes)
                f["needs_review"] |= not compared
                if f["fault"] != "normal":
                    state[i] = "fault"
                    found.append(f)
        return found, state.tolist()

    def _segment(self, img: Image.Image) -> tuple[list[dict], dict[str, str]]:
        model, meta = self._get("segmenter")
        size, classes = meta["size"], meta["classes"]
        x = torch.from_numpy(np.asarray(img.convert("L").resize((size, size), Image.BILINEAR)).copy())[None]
        with torch.no_grad():
            prob = model(gray_to_input(x.to(self.dev)))[0].float().sigmoid().cpu().numpy()
        on = {c: prob[i] > cut for i, (c, cut) in enumerate(zip(classes, meta.get("cuts") or [0.5] * len(classes)))}
        cell = ~(on["non_cell"] | on["busbar"])
        out, masks = [], {}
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
            masks[c] = png(m)
        return out, masks

    def guess_mode(self, img: Image.Image) -> str:
        """Best guess of the photo type; the visitor can change it."""
        a = np.asarray(img.convert("RGB").resize((64, 64)), np.int16)
        if (a.max(2) - a.min(2)).mean() > 6:
            return "rgb"
        if max(img.size) < 150:
            return "thermal_module"
        if 0.95 < img.width / img.height < 1.05:  # cells are square, thermal cameras take wider photos
            return "el_cell"
        if (self.dir / FILES["det_thermal"]).exists():
            with self.lock:
                if len(self._detect("det_thermal", img, 640, 1000)) >= 3:
                    return "thermal_field"
        return "thermal_module"

    def analyze(self, img: Image.Image, mode: str, previous: dict | None = None, days: float | None = None) -> dict:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        with self.lock:  # one request at a time keeps memory use predictable on a small server
            notes, steps, masks, t = [], [], {}, time.perf_counter()

            def step(name):
                nonlocal t
                now = time.perf_counter()
                steps.append({"name": name, "seconds": round(now - t, 2)})
                t = now
            full = [(0, 0, img.width, img.height, 1.0)]
            if mode == "rgb":
                boxes = self._detect("det_rgb", img, 1280, 3000)
                found, panels = [], boxes
                states = ["not_judged"] * len(boxes)
                step("Find the panels")
                notes.append("RGB photos: panels are located only. There is no RGB fault model yet.")
            elif mode == "thermal_field":
                panels = self._detect("det_thermal", img, 640, 1000)
                step("Find the panels")
                found, states = self._field_faults(img, panels, notes) if len(panels) else ([], [])
                step("Check every panel")
            elif mode == "thermal_module":
                p, classes = self._probabilities([img])
                panels, found = full, [self._name(1, full[0][:4], p[0], classes)]
                step("Name the fault")
            else:
                panels = full
                found, masks = self._segment(img)
                step("Scan for damage")
        guesses = found[0]["guesses"] if mode == "thermal_module" else []
        if mode in ("thermal_module", "el_cell"):
            states = ["fault" if any(f["fault"] != "normal" for f in found) else "ok"]
        fixed = []
        if previous is not None:
            fixed = self._compare(found, previous, mode, (img.width, img.height), days or 365, notes, panels, states)
        faults = sorted((f for f in found if f["fault"] != "normal"), key=lambda f: (-f["score"], -f["confidence"], f["id"]))
        for rank, f in enumerate(faults, 1):
            f["rank"] = rank
        if not len(panels):
            notes.append("No panels were found in this image.")
        if mode != "rgb":
            step("Rank by priority")
        return {"mode": mode, "width": img.width, "height": img.height, "panels": len(panels), "faults": faults,
                "panel_boxes": [[round(float(v), 1) for v in b[:4]] for b in panels],
                "panel_confidence": [round(float(b[4]), 3) for b in panels], "panel_state": states, "guesses": guesses,
                "masks": masks, "fixed": fixed, "steps": steps, "notes": notes}

    def _compare(self, found, previous, mode, size, days, notes, panels=(), states=()) -> list[dict]:
        """Match faults with an earlier report of the same view by box overlap, then re-score them. Returns the faults that are gone."""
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
        now = [f for f in found if f["fault"] != "normal"]
        seen = [p for p, s in zip(panels, states) if s in ("ok", "fault")]  # a panel that was not judged now is not "fixed"
        return [{"fault": o["fault"], "box": o["box"]} for o in old_faults
                if not any(box_iou(f["box"], o["box"]) >= 0.3 and (mode != "el_cell" or f["fault"] == o["fault"]) for f in now)
                and (mode == "el_cell" or any(box_iou(p, o["box"]) >= 0.3 for p in seen))
                and not (mode == "el_cell" and any(f["fault"] == o["fault"] for f in now))]

    def score(self, fault: str, area: float | None, weights: dict | None = None, previous: tuple[str, float] | None = None,
              days: float = 365, safety: bool = True) -> dict:
        """Priority of one fault with other weights, for the repair planner. safety=False ignores the lowest score of risky faults."""
        rules = self.rules
        if not safety:
            rules = {**rules, "faults": {k: {**v, "floor": 0} for k, v in rules["faults"].items()}}
        if weights:
            total = sum(weights.values())
            if set(weights) != set(rules["weights"]) or min(weights.values()) < 0 or weights["severity"] + weights["area"] <= 0:
                raise ValueError("the weights are not valid")
            rules = {**rules, "weights": {k: v / total for k, v in weights.items()}}
        area = rules["faults"][fault]["area"] if area is None else area
        worse = None if previous is None else worsening(previous, (fault, area), days, rules)
        r = priority(fault, area, rules, worse)
        w, share = rules["weights"], 1.0 if worse is None else 1 - rules["weights"]["worsening"]
        both = w["severity"] + w["area"]
        r["parts"] = {"severity": round(100 * share * w["severity"] / both * r["severity"], 1), "area": round(100 * share * w["area"] / both * r["area"], 1),
                      "worsening": round(100 * w["worsening"] * (worse or 0), 1)}
        r["floor"] = rules["faults"][fault]["floor"]
        return r


def png(mask: np.ndarray) -> str:
    """A yes/no mask as a small PNG for the browser: white where True, transparent elsewhere."""
    buf = io.BytesIO()
    a = np.zeros((*mask.shape, 2), np.uint8)
    a[..., 0], a[..., 1] = 255, mask * 255
    Image.fromarray(a, "LA").save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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
    (out / "metrics.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    import sys
    export(Path(sys.argv[1] if len(sys.argv) > 1 else "runs"), Path(sys.argv[2] if len(sys.argv) > 2 else "models"))

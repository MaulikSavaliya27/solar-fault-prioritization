"""Pick a few test photos of each type for the website demo, with their true answers.

Only the test split is used, so no model has seen these photos in training.
Output: runs/examples/{rgb,thermal_field,thermal_module,el_cell}/ and runs/examples/examples.json

    python -m solar_data.pick_examples
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from pathlib import Path


def read(path: Path) -> list[dict]:
    if not path.exists():
        print(f"  not found, skipped: {path}")
        return []
    with open(path, newline="") as f:
        return [dict(r, path=r["path"].replace("\\", "/"), mask_path=r.get("mask_path", "").replace("\\", "/")) for r in csv.DictReader(f)]


def spread(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n rows, taking turns between the sources and groups (stations, scenes) so the photos differ."""
    rows, out, seen = rng.sample(rows, len(rows)), [], {}
    for r in rows:
        key = (r["source"], r.get("group", ""))
        seen[key] = r["turn"] = seen.get(key, -1) + 1
    by_source = {}
    for r in sorted(rows, key=lambda r: r["turn"]):
        by_source.setdefault(r["source"], []).append(r)
    while len(out) < n and any(by_source.values()):
        out += [v.pop(0) for v in by_source.values() if v][:n - len(out)]
    return out


def main(merged: Path, runs: Path, out: Path) -> int:
    rng, items = random.Random(0), []
    if out.exists():
        shutil.rmtree(out)

    def add(mode: str, src: Path, **truth) -> None:
        dest = out / mode / f"{mode}_{sum(i['mode'] == mode for i in items) + 1:02d}{src.suffix.lower()}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        items.append({"mode": mode, "file": dest.relative_to(out).as_posix(), "original": src.name, **truth})

    for mode, folders, n in (("rgb", ("det_rgb", "pvis10k_yolo"), 12), ("thermal_field", ("det_thermal",), 12)):
        rows = [dict(r, root=merged / d) for d in folders for r in read(merged / d / "index.csv")
                if r["split"] == "test" and 3 <= int(r["boxes"]) <= 400]
        for r in spread(rows, n, rng):
            img = r["root"] / r["path"]
            label = (r["root"] / r["path"].replace("images/", "labels/", 1)).with_suffix(".txt")
            boxes = [[float(v) for v in line.split()[1:5]] for line in label.read_text().splitlines() if line.strip()]
            add(mode, img, source=r["source"], boxes_xywhn=boxes)

    rows = read(runs / "cls_convnext/predictions_test.csv")
    for label in sorted({r["true"] for r in rows}):  # three right answers and one mistake per fault
        mine = [r for r in rows if r["true"] == label]
        for r in (spread([r for r in mine if r["predicted"] == label], 3, rng) + spread([r for r in mine if r["predicted"] != label], 1, rng)):
            add("thermal_module", merged / "thermal_cls" / r["path"], source=r["source"], true=label,
                cluster_prediction=r["predicted"], cluster_confidence=float(r["confidence"]))

    rows = [r for r in read(merged / "el_seg/index.csv") if r["split"] == "test"]
    for r in spread(rows, 24, rng):
        root = merged / "el_seg"
        add("el_cell", root / r["path"], source=r.get("orig_source") or r["source"])
        mask = out / "el_cell" / (Path(items[-1]["file"]).stem + "_mask.png")
        shutil.copyfile(root / r["mask_path"], mask)
        items[-1]["mask"] = mask.relative_to(out).as_posix()

    count = {m: sum(i["mode"] == m for i in items) for m in ("rgb", "thermal_field", "thermal_module", "el_cell")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples.json").write_text(json.dumps(items, indent=1))
    print("example photos:", count)
    return 0 if all(count.values()) else 1


if __name__ == "__main__":
    sys.exit(main(Path("data/merged"), Path("runs"), Path("runs/examples")))

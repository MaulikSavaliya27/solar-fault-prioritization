"""Merged sets B, C, D: object detection in YOLO format (Ultralytics-ready).

  det_rgb      C. RGB panel detection, for pretraining:  PVIS-10K + CTU (RGB part)
  det_thermal  B. Thermal panel detection, fine-tuning:   Zenodo 16420123 + CTU (thermal part)
  det_el       D. EL defect detection:                     PVEL-AD (when you have it)

Each source's annotations are detected automatically: COCO json, Pascal VOC xml,
or YOLO txt (boxes or polygons). Polygons and masks become boxes. Every class
whose name means "PV panel / module" becomes class 0 `panel`; other classes
(e.g. thermal fault boxes) keep their names after it.

Large images (PVIS-10K is 5280x3956 with hundreds of panels each) are cut into
overlapping tiles so small panels stay visible at training resolution.

Output per set:
    <out>/<set>/images/{train,val,test}/...   <out>/<set>/labels/{train,val,test}/...
    <out>/<set>/data.yaml                      <out>/<set>/index.csv

Usage:
    python -m solar_data.merge_detection --root data --out data/merged --sets det_rgb det_thermal
    python -m solar_data.merge_detection --root data --out data/merged --sets det_el
    # add your own extra YOLO/COCO/VOC folder (e.g. a Roboflow export) to a set:
    python -m solar_data.merge_detection --sets det_rgb --extra roboflow_pv=path/to/export:det_rgb
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image

from .common import IMG_EXT, assign_splits, file_md5, link_or_copy, list_images, norm, summarize, write_index

Image.MAX_IMAGE_PIXELS = None  # large drone frames

PANEL_WORDS = ("panel", "module", "pv", "solar", "photovoltaic")
FAULT_WORDS = ("hot", "fault", "defect", "crack", "diode", "anomal", "soil", "shadow", "dirt", "damage", "broken", "open", "short")
SPLIT_WORDS = {"train": "train", "training": "train", "trainval": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}

# Sources whose YOLO labels ship without class names (Zenodo 16420123 annotates only PV panels)
CLASS_NAMES = {"zenodo_det": {"0": "panel"}}

# Frames of one video or flight show the same panels: they share a group, so they never end up in two splits
SCENES = {"ctu": re.compile(r"(?:C_)?(DJI_\d{8}|frame|img)(?=[_\d])")}


@dataclass
class Item:
    image: Path
    boxes: list[tuple[str, float, float, float, float]] = field(default_factory=list)  # name, x1, y1, x2, y2 (pixels)
    split: str = ""
    group: str = ""


def is_panel(name: str) -> bool:
    n = name.lower()
    return any(w in n for w in PANEL_WORDS) and not any(w in n for w in FAULT_WORDS)


def split_from_path(p: Path) -> str:
    for part in reversed(p.parts[:-1]):
        s = SPLIT_WORDS.get(part.lower())
        if s:
            return s
    return ""


# --------------------------------------------------------------------------- readers
def read_coco(folder: Path) -> list[Item]:
    items: list[Item] = []
    by_name = {p.name: p for p in list_images(folder)}
    for js in folder.rglob("*.json"):
        try:
            d = json.loads(js.read_text())
        except Exception:
            continue
        if not (isinstance(d, dict) and "images" in d and "annotations" in d):
            continue
        cats = {c["id"]: c["name"] for c in d.get("categories", [])}
        anns = defaultdict(list)
        for a in d["annotations"]:
            if "bbox" in a and a["bbox"]:
                x, y, w, h = a["bbox"]
            elif a.get("segmentation") and isinstance(a["segmentation"], list):
                xs = [v for poly in a["segmentation"] for v in poly[0::2]]
                ys = [v for poly in a["segmentation"] for v in poly[1::2]]
                x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
            else:
                continue
            if w > 1 and h > 1:
                anns[a["image_id"]].append((cats.get(a["category_id"], str(a["category_id"])), x, y, x + w, y + h))
        for im in d["images"]:
            p = js.parent / im["file_name"]
            if not p.exists():
                p = by_name.get(Path(im["file_name"]).name)
            if p is None or not p.exists():
                continue
            items.append(Item(p, anns.get(im["id"], []), split_from_path(p) or split_from_path(js)))
    return items


def read_voc(folder: Path) -> list[Item]:
    by_stem = {p.stem: p for p in list_images(folder)}
    items = []
    for x in folder.rglob("*.xml"):
        try:
            root = ET.parse(x).getroot()
        except ET.ParseError:
            continue
        if root.tag != "annotation":
            continue
        fname = root.findtext("filename") or x.stem
        p = by_stem.get(Path(fname).stem) or by_stem.get(x.stem)
        if p is None:
            continue
        boxes = []
        for o in root.iter("object"):
            b = o.find("bndbox")
            if b is None:
                continue
            boxes.append((o.findtext("name", "obj").strip(), float(b.findtext("xmin")), float(b.findtext("ymin")),
                          float(b.findtext("xmax")), float(b.findtext("ymax"))))
        items.append(Item(p, boxes, split_from_path(p) or split_from_path(x)))
    return items


def yolo_class_names(folder: Path) -> dict[int, str]:
    for y in list(folder.rglob("data.yaml")) + list(folder.rglob("*.yaml")):
        try:
            d = yaml.safe_load(y.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "names" in d:
            n = d["names"]
            return dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}
    for t in list(folder.rglob("classes.txt")) + list(folder.rglob("*.names")):
        names = [l.strip() for l in t.read_text().splitlines() if l.strip()]
        return dict(enumerate(names))
    return {}


def find_yolo_label(img: Path) -> Path | None:
    cands = [img.with_suffix(".txt")]
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() in ("images", "imgs", "image"):
            for rep in ("labels", "label", "annotations"):
                q = Path(*parts[:i], rep, *parts[i + 1:]).with_suffix(".txt")
                cands.append(q)
        elif parts[i].lower() == "images_all":  # CTU
            cands.append(Path(*parts[:i], "annotations_yolo", *parts[i + 1:]).with_suffix(".txt"))
    return next((c for c in cands if c.exists()), None)


def yolo_objects(line: str) -> list[list[str]]:
    """A line is a class and 4 numbers (box) or a class and x y pairs (polygon), so it has an odd number of values.
    CTU has lines where two panels of 4 corners (9 values each) were joined: those are separated again."""
    v = line.split()
    if len(v) % 2:
        return [v] if len(v) >= 5 else []
    return [v[i:i + 9] for i in range(0, len(v) - 8, 9)]


def read_yolo(folder: Path) -> list[Item]:
    names = yolo_class_names(folder)
    items = []
    for p in list_images(folder):
        lab = find_yolo_label(p)
        if lab is None:
            continue
        with Image.open(p) as im:
            W, H = im.size
        boxes = []
        for v in (o for line in lab.read_text().splitlines() for o in yolo_objects(line)):
            c, nums = int(float(v[0])), [float(t) for t in v[1:]]
            if len(nums) == 4:  # cx cy w h
                cx, cy, w, h = nums
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            else:  # polygon x1 y1 x2 y2 ...
                xs, ys = nums[0::2], nums[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            boxes.append((names.get(c, str(c)), x1 * W, y1 * H, x2 * W, y2 * H))
        items.append(Item(p, list(dict.fromkeys(boxes)), split_from_path(p)))  # CTU repeats many labels
    if items and not names:
        print(f"  [warn] {folder}: YOLO labels but no class-name file; classes kept as numbers")
    return items


def read_any(folder: Path) -> list[Item]:
    for reader in (read_coco, read_voc, read_yolo):
        items = reader(folder)
        if items and any(it.boxes for it in items):
            print(f"  {folder.name}: {reader.__name__[5:].upper()} annotations, {len(items)} images, "
                  f"{sum(len(i.boxes) for i in items)} boxes")
            return items
    print(f"  [warn] {folder}: no COCO / VOC / YOLO annotations recognised. Run: python -m solar_data.inspect_data {folder}")
    return []


# --------------------------------------------------------------------------- modality split for CTU
def looks_thermal(p: Path) -> bool:
    words = [w.lower() for w in re.split(r"[\\/_\-. ]", str(p))]
    if any(w in ("thermal", "thermo", "ir", "tir", "infrared", "lwir") for w in words):
        return True
    if any(w in ("rgb", "visual", "vis", "visible", "color") for w in words):
        return False
    with Image.open(p) as im:
        w, h = im.size
        if im.mode in ("L", "I", "I;16", "F"):
            return True
    return w <= 640 and h <= 512


# --------------------------------------------------------------------------- tiling + writing
def tiles(W: int, H: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    if size <= 0 or (W <= 1.5 * size and H <= 1.5 * size):  # only cut clearly large frames
        return [(0, 0, W, H)]
    step = int(size * (1 - overlap))
    xs = list(range(0, max(W - size, 0) + 1, step)) or [0]
    ys = list(range(0, max(H - size, 0) + 1, step)) or [0]
    if xs[-1] + size < W:
        xs.append(W - size)
    if ys[-1] + size < H:
        ys.append(H - size)
    return [(x, y, min(x + size, W), min(y + size, H)) for y in ys for x in xs]


def write_set(name: str, items: list[Item], out: Path, tile: int, overlap: float, empty_keep: float,
              min_visible: float, seed: int) -> None:
    rng = random.Random(seed)
    has_panel = any(is_panel(b[0]) for it in items for b in it.boxes)
    class_names = (["panel"] if has_panel else []) + sorted({b[0] for it in items for b in it.boxes if not is_panel(b[0])})
    cid = {c: i for i, c in enumerate(class_names)}
    rows = [{"item": it, "source": it.group.split(":")[0], "group": it.group, "split": it.split,
             "label": ""} for it in items]
    assign_splits(rows, seed=seed, stratify=None)
    dest = out / name
    if dest.exists():
        shutil.rmtree(dest)
    index, n_img, n_box = [], 0, Counter()
    seen, stems, repeats = set(), {}, 0
    for r in rows:
        it: Item = r["item"]
        digest = file_md5(it.image)
        if digest in seen:  # some releases ship the same file several times, even across splits
            repeats += 1
            continue
        seen.add(digest)
        base = f"{r['source']}__{it.image.stem}"
        if stems.setdefault(base, digest) != digest:  # different image, same file name
            base += f"_{digest[:8]}"
        split = r["split"]
        with Image.open(it.image) as im:
            im.load()
            W, H = im.size
            for (x0, y0, x1, y1) in tiles(W, H, tile, overlap):
                lines = []
                for (c, bx1, by1, bx2, by2) in it.boxes:
                    cx1, cy1, cx2, cy2 = max(bx1, x0), max(by1, y0), min(bx2, x1), min(by2, y1)
                    if cx2 <= cx1 or cy2 <= cy1:
                        continue
                    full = (bx2 - bx1) * (by2 - by1)
                    if full <= 0 or (cx2 - cx1) * (cy2 - cy1) / full < min_visible:
                        continue
                    tw, th = x1 - x0, y1 - y0
                    k = cid["panel"] if is_panel(c) else cid[c]
                    lines.append(f"{k} {((cx1 + cx2) / 2 - x0) / tw:.6f} {((cy1 + cy2) / 2 - y0) / th:.6f} "
                                 f"{(cx2 - cx1) / tw:.6f} {(cy2 - cy1) / th:.6f}")
                    n_box[class_names[k]] += 1
                tiled = (x0, y0, x1, y1) != (0, 0, W, H)
                if tiled and not lines and rng.random() > empty_keep:
                    continue
                stem = base + (f"__{x0}_{y0}" if tiled else "")
                ext = ".jpg" if tiled else it.image.suffix.lower()
                ip = dest / "images" / split / f"{stem}{ext}"
                lp = dest / "labels" / split / f"{stem}.txt"
                ip.parent.mkdir(parents=True, exist_ok=True)
                lp.parent.mkdir(parents=True, exist_ok=True)
                if tiled:
                    im.crop((x0, y0, x1, y1)).convert("RGB").save(ip, quality=95)
                else:
                    link_or_copy(it.image, ip)
                lp.write_text("\n".join(lines) + ("\n" if lines else ""))
                index.append({"path": str(ip.relative_to(dest)), "source": r["source"], "split": split,
                              "group": r["group"], "orig_image": str(it.image), "boxes": len(lines)})
                n_img += 1
    split_dirs = {s: [str((dest / "images" / s).resolve())] for s in ("train", "val", "test")}
    # PVIS-10K streamed separately by pvis_stream.py (class 0 = panel): add its folders
    pvis = out / "pvis10k_yolo"
    if name == "det_rgb" and pvis.exists() and class_names[:1] == ["panel"]:
        for s in split_dirs:
            if (pvis / "images" / s).exists():
                split_dirs[s].append(str((pvis / "images" / s).resolve()))
        print(f"  det_rgb: added streamed PVIS-10K folders from {pvis}")
    yaml.safe_dump({"train": split_dirs["train"], "val": split_dirs["val"], "test": split_dirs["test"],
                    "names": dict(enumerate(class_names))},
                   open(dest / "data.yaml", "w"), sort_keys=False)
    write_index(index, dest / "index.csv", ["path", "source", "split", "group", "orig_image", "boxes"])
    if repeats:
        print(f"  {name}: dropped {repeats} repeated copies of the same image")
    print(f"\n{name}: {n_img} images, boxes per class {dict(n_box)}")
    summarize(index)


# --------------------------------------------------------------------------- main
def load_source(key: str, root: Path, group_by: str = "image") -> list[Item]:
    raw = root / "raw" / key
    if not raw.exists():
        print(f"  [warn] {raw} missing, skipping {key}")
        return []
    items = read_any(raw)
    if not items and list_images(raw):
        raise SystemExit(f"{key}: there are images in {raw} but no labels were found for them")
    for it in items:
        it.boxes = [(CLASS_NAMES.get(key, {}).get(b[0], b[0]), *b[1:]) for b in it.boxes]
        rel = it.image.relative_to(raw)
        # PVIS-10K: one folder per station -> split by station (no station in two splits)
        g = rel.parts[0] if (group_by == "top_folder" and len(rel.parts) > 1) else it.image.stem
        scene = SCENES[key].match(it.image.stem) if key in SCENES else None
        it.group = f"{key}:{scene[1] if scene else g}"
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/merged"))
    ap.add_argument("--sets", nargs="+", default=["det_rgb", "det_thermal"], choices=["det_rgb", "det_thermal", "det_el"])
    ap.add_argument("--extra", nargs="*", default=[], help="name=folder:set  extra annotated folder to add")
    ap.add_argument("--tile-rgb", type=int, default=1280, help="tile size for large RGB images (0 = no tiling)")
    ap.add_argument("--tile-el", type=int, default=0)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--empty-keep", type=float, default=0.1, help="fraction of empty tiles to keep")
    ap.add_argument("--min-visible", type=float, default=0.5, help="min visible fraction of a cut box")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sets: dict[str, list[Item]] = {s: [] for s in args.sets}
    if "det_rgb" in sets or "det_thermal" in sets:
        print("== reading sources")
        ctu = load_source("ctu", args.root)
        ctu_th = [it for it in ctu if looks_thermal(it.image)]
        ctu_rgb = [it for it in ctu if not looks_thermal(it.image)]
        if ctu:
            print(f"  ctu split by modality: {len(ctu_rgb)} RGB, {len(ctu_th)} thermal (53 / 16 expected)")
        if "det_rgb" in sets:
            sets["det_rgb"] += load_source("pvis10k", args.root, group_by="top_folder") + ctu_rgb
        if "det_thermal" in sets:
            sets["det_thermal"] += load_source("zenodo_det", args.root) + ctu_th
    if "det_el" in sets:
        sets["det_el"] += load_source("pvel_ad", args.root)
    for spec in args.extra:
        name, rest = spec.split("=", 1)
        folder, target = rest.rsplit(":", 1)
        items = read_any(Path(folder))
        for it in items:
            it.group = f"{name}:{it.image.stem}"
        sets.setdefault(target, []).extend(items)

    for name, items in sets.items():
        pvis = args.out / "pvis10k_yolo"
        if not items and name == "det_rgb" and pvis.exists():
            # only the streamed PVIS-10K is available: point det_rgb at it
            (args.out / name).mkdir(parents=True, exist_ok=True)
            yaml.safe_dump({s: [str((pvis / "images" / s).resolve())] for s in ("train", "val", "test")}
                           | {"names": {0: "panel"}}, open(args.out / name / "data.yaml", "w"), sort_keys=False)
            print(f"\n{name}: only streamed PVIS-10K found; data.yaml points at {pvis}")
            continue
        if not items:
            print(f"\n{name}: no data, skipped")
            continue
        tile = args.tile_rgb if name == "det_rgb" else args.tile_el if name == "det_el" else 0
        write_set(name, items, args.out, tile, args.overlap, args.empty_keep, args.min_visible, args.seed)


if __name__ == "__main__":
    main()

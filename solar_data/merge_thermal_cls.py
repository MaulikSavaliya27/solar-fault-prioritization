"""Merged set A: thermal fault classification.

InfraredSolarModules + sUAS IR (Zenodo 20860870), mapped to the unified classes
in configs/thermal_taxonomy.yaml.

Output (ImageFolder layout, usable by torchvision / timm / Ultralytics classify):
    <out>/train/<class>/<source>__<file>
    <out>/val/<class>/...
    <out>/test/<class>/...
    <out>/index.csv      one row per image: path, label, orig_label, source, split, ...
    <out>/classes.json   class list, counts, suggested class weights

Usage:
    python -m solar_data.merge_thermal_cls --root data --out data/merged/thermal_cls
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

from .common import link_or_copy, assign_splits, list_images, merge_duplicate_groups, norm, summarize, write_index

HERE = Path(__file__).resolve().parent.parent


def load_taxonomy(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    cfg = yaml.safe_load(path.read_text())["unified"]
    classes = list(cfg)
    lookup: dict[str, dict[str, str]] = {}
    for uni, per_src in cfg.items():
        for src, names in per_src.items():
            for n in names:
                lookup.setdefault(src, {})[norm(n)] = uni
    return classes, lookup


def ism_items(raw: Path) -> list[tuple[Path, str]]:
    metas = list(raw.rglob("module_metadata.json"))
    if not metas:
        raise SystemExit(f"module_metadata.json not found under {raw}; run download first")
    meta_path = metas[0]
    meta = json.loads(meta_path.read_text())
    items = []
    for _, rec in meta.items():
        p = meta_path.parent / rec["image_filepath"]
        if p.exists():
            items.append((p, rec["anomaly_class"]))
    return items


def folder_label_items(raw: Path, known: dict[str, str]) -> tuple[list[tuple[Path, str]], Counter]:
    """Label = the nearest parent folder whose name is a known class. Falls back to
    the filename prefix before the first '_' or digit run."""
    items, unknown = [], Counter()
    for p in list_images(raw):
        label = None
        for parent in p.relative_to(raw).parents:
            if parent.name and norm(parent.name) in known:
                label = parent.name
                break
        if label is None:
            stem = p.stem.split("_")[0].rstrip("0123456789-")
            if norm(stem) in known:
                label = stem
        if label is None:
            unknown[p.parent.name] += 1
            continue
        items.append((p, label))
    return items, unknown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/merged/thermal_cls"))
    ap.add_argument("--taxonomy", type=Path, default=HERE / "configs" / "thermal_taxonomy.yaml")
    ap.add_argument("--sources", nargs="+", default=["ism", "suas_ir"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    classes, lookup = load_taxonomy(args.taxonomy)
    rows: list[dict] = []
    for src in args.sources:
        raw = args.root / "raw" / src
        if not raw.exists():
            print(f"[warn] {raw} missing, skipping {src}")
            continue
        if src == "ism":
            items = ism_items(raw)
        else:
            items, unknown = folder_label_items(raw, lookup.get(src, {}))
            if unknown:
                print(f"[warn] {src}: {sum(unknown.values())} images in folders with no class match: {dict(unknown.most_common(10))}")
                print(f"       add those folder names to {args.taxonomy} if they are classes")
        miss = Counter()
        for p, orig in items:
            uni = lookup.get(src, {}).get(norm(orig))
            if uni is None:
                miss[orig] += 1
                continue
            with Image.open(p) as im:
                w, h = im.size
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            rows.append({"src_path": str(p), "label": uni, "orig_label": orig, "source": src,
                         "group": f"{src}:{p.stem}", "split": "", "md5": digest, "width": w, "height": h})
        if miss:
            print(f"[warn] {src}: labels not in taxonomy, skipped: {dict(miss)}")
        print(f"{src}: {sum(1 for r in rows if r['source'] == src)} images")

    if not rows:
        raise SystemExit("no images found")
    # exact duplicates (identical bytes) share a group; cross-source copies dropped
    dropped = merge_duplicate_groups(rows, hash_key="md5")
    print(f"dropped {dropped} cross-source duplicate files")
    assign_splits(rows, seed=args.seed, stratify="label")

    if args.out.exists():
        shutil.rmtree(args.out)
    for r in rows:
        src = Path(r["src_path"])
        rel = Path(r["split"]) / r["label"] / f"{r['source']}__{src.name}"
        link_or_copy(src, args.out / rel)
        r["path"] = str(rel)

    write_index(rows, args.out / "index.csv",
                ["path", "label", "orig_label", "source", "split", "group", "width", "height", "md5"])
    train_counts = Counter(r["label"] for r in rows if r["split"] == "train")
    n = sum(train_counts.values())
    weights = {c: round(n / (len(classes) * train_counts[c]), 4) for c in classes if train_counts[c]}
    json.dump({"classes": [c for c in classes if train_counts[c]],
               "train_counts": dict(train_counts), "class_weights": weights},
              open(args.out / "classes.json", "w"), indent=2)
    print("\nimages per source / split:")
    summarize(rows)
    print("\ntrain images per class:")
    for c in classes:
        print(f"    {c:24s} {train_counts.get(c, 0)}")
    sizes = Counter((r["source"], f"{r['width']}x{r['height']}") for r in rows)
    print("\nmost common image sizes:", sizes.most_common(4))
    print(f"\nwrote {len(rows)} images to {args.out}")


if __name__ == "__main__":
    main()

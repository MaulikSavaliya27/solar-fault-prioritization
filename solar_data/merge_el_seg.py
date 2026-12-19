"""Merged set E: EL damage segmentation.

Pratt et al. benchmark (dataset_20221008, 29 classes) + MultiSolSegment (4 classes),
reduced to the shared classes in configs/el_seg_classes.yaml:
    crack, dark_inactive, busbar, non_cell

Masks are written as uint8 PNG bitmasks: bit k set = pixel belongs to class k.
Classes may overlap. Decode in a dataloader with:
    m = np.array(Image.open(p)); target = (m[..., None] >> np.arange(K)) & 1   # HxWxK

Dataset-shipped flips/rotations are dropped (Pratt) or grouped with their
original (MultiSolSegment) so a copy never sits in a different split from its
original. Augment at training time instead.

Usage:
    python -m solar_data.merge_el_seg --root data --out data/merged/el_seg
    python -m solar_data.merge_el_seg --commercial-safe   # drops the ELPV-derived (BMRK) images
"""
from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from .common import assign_splits, canonical_phash, list_images, merge_duplicate_groups, summarize, write_index

HERE = Path(__file__).resolve().parent.parent
AUG_PREFIX = re.compile(r"^(flip|mirror|rotate)_\d+_")


def pratt_items(raw: Path, cfg: dict, classes: list[str], commercial_safe: bool, by_module: bool = True) -> list[dict]:
    base = next(raw.rglob("dataset_20221008"), None)
    if base is None:
        print(f"[warn] dataset_20221008 not found under {raw}")
        return []
    lut = np.zeros(256, dtype=np.uint8)
    for k, cname in enumerate(classes):
        for v in cfg.get(cname, []):
            lut[v] |= 1 << k
    rows = []
    for split, folder in (("train", "train"), ("val", "val"), ("test", "test")):
        for ip in sorted((base / f"el_images_{folder}").glob("*.png")):
            if AUG_PREFIX.match(ip.name):
                continue
            mp = base / f"el_masks_{folder}" / ip.name
            if not mp.exists():
                continue
            src_tag = ip.stem.split("_")[0]  # ARTS, CFVS, CSIR, BMRK (=ELPV), SDLE (=CWRU)
            if commercial_safe and src_tag == "BMRK":
                continue
            module = "_".join(ip.stem.split("_")[:2])
            rows.append({"kind": "pratt", "img": ip, "mask": mp, "lut": lut, "source": "pratt",
                         "orig_source": src_tag, "group": f"pratt:{module if by_module else ip.stem}", "split": split})
    return rows


def _is_mask(a: np.ndarray, nch: int) -> bool:
    return a.ndim >= 3 and nch in (a.shape[-1], a.shape[1] if a.ndim == 4 else a.shape[0]) and \
        (a.dtype == bool or (np.issubdtype(a.dtype, np.integer) and a.max() <= 1))


def _channels_last(a: np.ndarray, nch: int) -> np.ndarray:
    if a.shape[-1] == nch:
        return a
    return np.moveaxis(a, 1 if a.ndim == 4 else 0, -1)


def _key(stem: str) -> str:
    s = re.sub(r"(?i)[_\-. ]?(masks?|labels?|gt|annotations?|images?|imgs?)$", "", stem)
    return re.sub(r"(?i)^(masks?|labels?|images?|imgs?)[_\-]", "", s)


def mss_items(raw: Path, cfg: dict, classes: list[str]) -> list[dict]:
    """MultiSolSegment: 4-channel .npy masks; images as .npy or image files. Handles
    one-file-per-sample and stacked (N,H,W,C) arrays."""
    nch = 4
    npys = sorted(raw.rglob("*.npy"))
    masks, images = {}, {}
    for f in npys:
        a = np.load(f, mmap_mode="r", allow_pickle=False)
        (masks if _is_mask(np.asarray(a[:1] if a.ndim == 4 else a), nch) else images)[f] = a
    for p in list_images(raw):
        images[p] = None
    chan = [cfg.get(c) for c in classes]
    rows = []
    if len(masks) == 1 and next(iter(masks.values())).ndim == 4:  # stacked arrays
        mf, m = next(iter(masks.items()))
        imf = next((f for f, a in images.items() if a is not None and a.ndim == 4 and a.shape[0] == m.shape[0]), None)
        if imf is None:
            print(f"[warn] multisolsegment: stacked masks {mf.name} {m.shape} but no image array with the same N")
            return []
        for i in range(m.shape[0]):
            rows.append({"kind": "mss", "img": (imf, i), "mask": (mf, i), "chan": chan, "source": "multisolsegment",
                         "orig_source": "multisolsegment", "group": f"mss:{i}", "split": ""})
        return rows
    by_key = {_key(p.stem): p for p in images}
    unpaired = 0
    for mf in masks:
        ip = by_key.get(_key(mf.stem))
        if ip is None or ip == mf:
            unpaired += 1
            continue
        rows.append({"kind": "mss", "img": (ip, None), "mask": (mf, None), "chan": chan, "source": "multisolsegment",
                     "orig_source": "multisolsegment", "group": f"mss:{_key(mf.stem)}", "split": ""})
    print(f"multisolsegment: {len(masks)} mask files, {len(rows)} paired, {unpaired} unpaired")
    if unpaired and not rows:
        print("  could not pair masks with images; run: python -m solar_data.inspect_data", raw)
    return rows


def load_pair(r: dict, nclasses: int) -> tuple[Image.Image, np.ndarray]:
    if r["kind"] == "pratt":
        img = Image.open(r["img"]).convert("L")
        bits = r["lut"][np.array(Image.open(r["mask"]))]
        return img, bits
    (ip, ii), (mf, mi) = r["img"], r["mask"]
    if ip.suffix == ".npy":
        a = np.load(ip, mmap_mode="r")
        a = np.asarray(a[ii] if ii is not None else a)
        if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
            a = np.moveaxis(a, 0, -1)
        if a.dtype != np.uint8:
            a = ((a - a.min()) / (a.max() - a.min() + 1e-9) * 255).astype(np.uint8)
        img = Image.fromarray(a if a.ndim == 2 else a[..., 0] if a.shape[-1] == 1 else a[..., :3]).convert("L")
    else:
        img = Image.open(ip).convert("L")
    m = np.load(mf, mmap_mode="r")
    m = _channels_last(np.asarray(m[mi] if mi is not None else m), 4)
    bits = np.zeros(m.shape[:2], dtype=np.uint8)
    for k, c in enumerate(r["chan"]):
        if c is not None:
            bits |= (m[..., c].astype(bool).astype(np.uint8) << k)
    return img, bits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/merged/el_seg"))
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "el_seg_classes.yaml")
    ap.add_argument("--commercial-safe", action="store_true", help="drop ELPV-derived images (CC BY-NC-SA)")
    ap.add_argument("--keep-official-split", action="store_true",
                    help="keep Pratt's own train/val/test exactly. By default cells of one module are kept "
                         "in one split, which moves some train cells into val/test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    classes = cfg["classes"]
    rows = []
    if (args.root / "raw" / "pratt").exists():
        rows += pratt_items(args.root / "raw" / "pratt", cfg["pratt"], classes, args.commercial_safe,
                            by_module=not args.keep_official_split)
    if (args.root / "raw" / "multisolsegment").exists():
        rows += mss_items(args.root / "raw" / "multisolsegment", cfg["multisolsegment"], classes)
    if not rows:
        raise SystemExit("no segmentation data found; run download first")

    # load once, hash (flip-invariant) for duplicate grouping
    print(f"hashing {len(rows)} images ...")
    for r in rows:
        img, bits = load_pair(r, len(classes))
        r["phash"] = canonical_phash(img)
    before = len(rows)
    dropped = merge_duplicate_groups(rows, "phash")
    print(f"flip/rotation copies grouped; {dropped} cross-source duplicates dropped (of {before})")
    assign_splits(rows, seed=args.seed, stratify=None)

    if args.out.exists():
        shutil.rmtree(args.out)
    pix = Counter()
    for r in rows:
        img, bits = load_pair(r, len(classes))
        name = f"{r['source']}__{Path(str(r['img'][0] if isinstance(r['img'], tuple) else r['img'])).stem}"
        if isinstance(r["img"], tuple) and r["img"][1] is not None:
            name += f"_{r['img'][1]:05d}"
        ip = args.out / "images" / r["split"] / f"{name}.png"
        mp = args.out / "masks" / r["split"] / f"{name}.png"
        ip.parent.mkdir(parents=True, exist_ok=True)
        mp.parent.mkdir(parents=True, exist_ok=True)
        img.save(ip)
        Image.fromarray(bits).save(mp)
        r["path"], r["mask_path"] = str(ip.relative_to(args.out)), str(mp.relative_to(args.out))
        for k, c in enumerate(classes):
            pix[c] += int(((bits >> k) & 1).sum())
        r["size"] = f"{img.size[0]}x{img.size[1]}"
    write_index(rows, args.out / "index.csv", ["path", "mask_path", "source", "orig_source", "split", "group", "size", "phash"])
    yaml.safe_dump({"classes": classes, "mask_encoding": "uint8 bitmask, bit k = class k",
                    "pixel_counts": dict(pix)}, open(args.out / "classes.yaml", "w"), sort_keys=False)
    print("\nimages per source / split:")
    summarize(rows)
    print("\nlabelled pixels per class:", dict(pix))
    print("image sizes:", Counter(r["size"] for r in rows).most_common(3), "(resize to one size in the dataloader)")
    print(f"wrote {len(rows)} pairs to {args.out}")


if __name__ == "__main__":
    main()

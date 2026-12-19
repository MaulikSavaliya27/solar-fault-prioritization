"""Stream the full PVIS-10K set into YOLO format within a small disk budget.

PVIS-10K is 10,065 drone photos at 5280x3956 (22 station zips, 31.3 GB, largest 4.3 GB).
This never keeps more than one station zip on disk:

  for each station zip (from the Zenodo record):
      download it -> read images straight from the zip (no extraction)
      -> shrink each image to --max-side px, re-encode JPEG at --quality
      -> write YOLO boxes (one class: panel) -> delete the zip -> next station

Splits follow the authors: zips named PVDataset_test_* are test only and never used
for training or tuning. Validation stations are held out of the official train stations.
Progress is saved per station: re-running resumes where it stopped.

Output: <out>/images/{train,val,test}/  <out>/labels/{...}  <out>/index.csv
merge_detection adds this folder to det_rgb/data.yaml automatically.

Usage:
    python -m solar_data.pvis_stream --root data --out data/merged/pvis10k_yolo
    python -m solar_data.pvis_stream --max-side 1280              # smaller files, same number of photos
    python -m solar_data.pvis_stream --budget-gb 7               # stop if output would pass 7 GB
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

from .common import IMG_EXT, download, write_index
from .download import ZENODO, zenodo_files

Image.MAX_IMAGE_PIXELS = None


def dir_size(p: Path) -> int:
    """Bytes under p. Hard-linked files are counted once, as quotas do."""
    if not p.exists():
        return 0
    seen, total = set(), 0
    for f in p.rglob("*"):
        if f.is_file():
            st = f.stat()
            if st.st_nlink > 1:
                if (st.st_dev, st.st_ino) in seen:
                    continue
                seen.add((st.st_dev, st.st_ino))
            total += st.st_size
    return total


def safe_name(name: str) -> bool:
    p = PurePosixPath(name)
    return not (p.is_absolute() or ".." in p.parts or (p.parts and p.parts[0] == "__MACOSX") or p.name.startswith("._"))


def read_coco_from_zip(z: zipfile.ZipFile) -> list[tuple[str, list[tuple[float, float, float, float]]]]:
    """Return [(member name of image, [(x1,y1,x2,y2), ...])] from every COCO json in the zip."""
    members = [n for n in z.namelist() if safe_name(n)]
    by_base = {PurePosixPath(n).name: n for n in members if PurePosixPath(n).suffix.lower() in IMG_EXT}
    out = []
    for js in [n for n in members if n.lower().endswith(".json")]:
        try:
            d = json.loads(z.read(js))
        except Exception:
            continue
        if not (isinstance(d, dict) and "images" in d and "annotations" in d):
            continue
        boxes = defaultdict(list)
        for a in d["annotations"]:
            if a.get("bbox"):
                x, y, w, h = a["bbox"]
            elif isinstance(a.get("segmentation"), list) and a["segmentation"]:
                xs = [v for poly in a["segmentation"] for v in poly[0::2]]
                ys = [v for poly in a["segmentation"] for v in poly[1::2]]
                x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
            else:
                continue
            boxes[a["image_id"]].append((x, y, x + w, y + h))
        base = str(PurePosixPath(js).parent)
        for im in d["images"]:
            cand = str(PurePosixPath(base) / im["file_name"]) if base != "." else im["file_name"]
            name = cand if cand in z.NameToInfo else by_base.get(PurePosixPath(im["file_name"]).name)
            if name:
                out.append((name, boxes.get(im["id"], [])))
    return out


def station_splits(names: list[str], val_stations: list[str]) -> dict[str, str]:
    """Official split from the zip name; val_stations are taken out of the official train stations."""
    out, ids = {}, {}
    for n in names:
        m = re.fullmatch(r"PVDataset_(train|test)_(\w+)\.zip", n)
        if not m:
            raise SystemExit(f"cannot read the official split from {n!r}; expected PVDataset_train_NNN.zip or PVDataset_test_NNN.zip")
        out[n], ids[m[2]] = m[1], n
    for v in val_stations:
        if v not in ids or out[ids[v]] != "train":
            raise SystemExit(f"validation station {v} is not an official train station")
        out[ids[v]] = "val"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/merged/pvis10k_yolo"))
    ap.add_argument("--max-side", type=int, default=1600, help="longest image side after shrinking")
    ap.add_argument("--quality", type=int, default=85, help="JPEG quality of stored images")
    ap.add_argument("--every", type=int, default=1, help="keep every Nth image (drone frames overlap a lot)")
    ap.add_argument("--min-box", type=float, default=4.0, help="drop boxes smaller than this (px, after shrinking)")
    ap.add_argument("--val-stations", nargs="+", default=["010", "029"], help="official train stations used for validation")
    ap.add_argument("--budget-gb", type=float, default=0, help="stop before the output passes this size (0 = no limit)")
    ap.add_argument("--max-stations", type=int, default=0, help="process only N stations (0 = all)")
    ap.add_argument("--data-limit-gb", type=float, default=0,
                    help="max size the whole --root folder may reach, incl. the station zip being processed. "
                         "Set this on quota systems (df does not show quotas). 0 = use free disk only")
    args = ap.parse_args()

    files = [f for f in zenodo_files(ZENODO["pvis10k"]) if f["name"].lower().endswith(".zip")]
    total = sum(f["size"] for f in files)
    print(f"PVIS-10K: {len(files)} station zips, {total / 1e9:.1f} GB to stream (one at a time)")
    splits = station_splits([f["name"] for f in files], args.val_stations)
    # validation first, then small to large, so an early stop still leaves a usable set
    files.sort(key=lambda f: (splits[f["name"]] != "val", f["size"]))
    if args.max_stations:
        files = files[: args.max_stations]
    tmp = args.root / "downloads" / "pvis10k_stream"
    done_dir = args.out / ".done"
    done_dir.mkdir(parents=True, exist_ok=True)
    settings = {"max_side": args.max_side, "quality": args.quality, "every": args.every, "min_box": args.min_box,
                "val_stations": sorted(args.val_stations)}
    settings_path = args.out / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise SystemExit(f"{args.out} was built with other settings {settings_path.read_text()}; "
                         f"use the same ones, or delete that folder to rebuild.")
    settings_path.write_text(json.dumps(settings))
    rows_path = args.out / "index.csv"
    rows: list[dict] = []
    if rows_path.exists():
        import csv
        rows = list(csv.DictReader(open(rows_path)))
    budget = args.budget_gb * 1e9
    used = dir_size(args.out)
    done_bytes = sum(f["size"] for f in files if (done_dir / f["name"][:-4]).exists())

    for k, f in enumerate(files, 1):
        station = f["name"][:-4]
        if (done_dir / station).exists():
            print(f"[{k}/{len(files)}] {station}: done earlier, skipping")
            continue
        est_out = f["size"] * (used / done_bytes if done_bytes else 0.25)  # stored bytes per zip byte so far
        if budget and used + est_out > budget:
            raise SystemExit(f"stopping before {station}: output is {used / 1e9:.2f} GB and this station would add about "
                             f"{est_out / 1e9:.2f} GB, past --budget-gb {args.budget_gb}. Finished stations are kept. To fit "
                             f"every photo, delete {args.out} and re-run with a smaller --max-side.")
        part = tmp / (f["name"] + ".part")
        have = part.stat().st_size if part.exists() else 0
        need = f["size"] - have + est_out + 0.3e9
        free = shutil.disk_usage(args.root if args.root.exists() else Path(".")).free
        if args.data_limit_gb:
            free = min(free, args.data_limit_gb * 1e9 - dir_size(args.root))
        if free < need:
            raise SystemExit(f"not enough room for {f['name']}: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB left "
                             f"(limit {args.data_limit_gb or 'free disk'} GB). Finished stations are kept; free space "
                             f"or lower --max-side, then re-run.")
        split = splits[f["name"]]
        print(f"[{k}/{len(files)}] {station} ({f['size'] / 1e9:.1f} GB) -> {split}")
        zpath = download(f["url"], tmp / f["name"], md5=f["md5"])
        n_img = n_box = 0
        with zipfile.ZipFile(zpath) as z:
            items = read_coco_from_zip(z)
            if not items:
                raise SystemExit(f"no COCO annotations recognised in {f['name']} (kept at {zpath} for inspection). "
                                 f"First members: {z.namelist()[:10]}")
            for i, (member, boxes) in enumerate(sorted(items)):
                if i % args.every:
                    continue
                with Image.open(io.BytesIO(z.read(member))) as im:
                    im = im.convert("RGB")
                    W, H = im.size
                    s = min(1.0, args.max_side / max(W, H))
                    if s < 1:
                        im = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
                    w2, h2 = im.size
                    lines = []
                    for (x1, y1, x2, y2) in boxes:
                        x1, y1 = max(0.0, x1 * s), max(0.0, y1 * s)
                        x2, y2 = min(w2, x2 * s), min(h2, y2 * s)
                        if x2 - x1 < args.min_box or y2 - y1 < args.min_box:
                            continue
                        lines.append(f"0 {(x1 + x2) / 2 / w2:.6f} {(y1 + y2) / 2 / h2:.6f} {(x2 - x1) / w2:.6f} {(y2 - y1) / h2:.6f}")
                    stem = f"pvis10k__{station}__{PurePosixPath(member).stem}"
                    ip = args.out / "images" / split / f"{stem}.jpg"
                    lp = args.out / "labels" / split / f"{stem}.txt"
                    ip.parent.mkdir(parents=True, exist_ok=True)
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    im.save(ip, quality=args.quality)
                    lp.write_text("\n".join(lines) + ("\n" if lines else ""))
                rows.append({"path": str(ip.relative_to(args.out)), "source": "pvis10k", "split": split,
                             "group": f"pvis10k:{station}", "orig_image": member, "boxes": len(lines)})
                n_img += 1
                n_box += len(lines)
        zpath.unlink()  # free the space before the next station
        write_index(rows, rows_path, ["path", "source", "split", "group", "orig_image", "boxes"])
        (done_dir / station).touch()
        used = dir_size(args.out)
        done_bytes += f["size"]
        proj = used / done_bytes * sum(x["size"] for x in files)
        print(f"  {n_img} images, {n_box} boxes. Output now {used / 1e9:.2f} GB; "
              f"projected for all stations: {proj / 1e9:.1f} GB")
        if budget and proj > budget:
            print(f"  WARNING: at this rate all stations need ~{proj / 1e9:.1f} GB, above the "
                  f"{args.budget_gb} GB budget. Consider a smaller --max-side.")
    print(f"\ndone: {len(rows)} images in {args.out} ({dir_size(args.out) / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()

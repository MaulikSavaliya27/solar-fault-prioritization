"""Print a quick summary of an extracted dataset folder: folder tree with file
counts, file types, sample image sizes, label-file samples and .npy shapes.
Reads files only; never runs anything inside the folder.

Usage:
    python -m solar_data.inspect_data data/raw/zenodo_det
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .common import IMG_EXT


def main(folder: Path, depth: int = 3) -> None:
    files = [p for p in folder.rglob("*") if p.is_file()]
    print(f"{folder}: {len(files)} files")
    print("by extension:", Counter(p.suffix.lower() for p in files).most_common(12))
    dirs = Counter(str(p.parent.relative_to(folder)) for p in files)
    print("\nfolders (files):")
    for d, n in sorted(dirs.items())[:60]:
        if d.count("/") < depth:
            print(f"  {d or '.'}  ({n})")
    imgs = [p for p in files if p.suffix.lower() in IMG_EXT]
    if imgs:
        sizes = Counter()
        for p in imgs[:: max(1, len(imgs) // 200)]:
            with Image.open(p) as im:
                sizes[(im.size, im.mode)] += 1
        print("\nimage size / mode (sampled):", sizes.most_common(6))
    for ext in (".txt", ".json", ".xml", ".yaml", ".csv"):
        sample = [p for p in files if p.suffix.lower() == ext][:2]
        for p in sample:
            print(f"\n--- {p.relative_to(folder)} (first 400 chars)")
            print(p.read_text(errors="replace")[:400])
    for p in [p for p in files if p.suffix.lower() == ".npy"][:6]:
        a = np.load(p, mmap_mode="r", allow_pickle=False)
        s = np.asarray(a[:1]) if a.ndim == 4 else np.asarray(a)
        print(f"\nnpy {p.relative_to(folder)}: shape {a.shape} dtype {a.dtype} "
              f"min {s.min()} max {s.max()} per-channel mean {np.round(s.reshape(-1, s.shape[-1]).mean(0), 3) if s.ndim >= 3 else ''}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))

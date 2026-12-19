"""Write a tiny synthetic 'panel' dataset, so training can be tested without real data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw


def make(out: Path, n: int = 16, size: int = 320) -> Path:
    rng = np.random.default_rng(0)
    for split, count in (("train", n), ("val", n // 4), ("test", n // 4)):
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            im = Image.fromarray(rng.integers(90, 150, (size, size, 3), dtype=np.uint8))
            d, lines = ImageDraw.Draw(im), []
            w, h = int(rng.integers(40, 60)), int(rng.integers(50, 70))
            for x in range(10, size - w, w + 12):
                for y in range(10, size - h, h + 12):
                    d.rectangle([x, y, x + w, y + h], fill=(20, 30, 90), outline=(220, 220, 220))
                    lines.append(f"0 {(x + w / 2) / size:.6f} {(y + h / 2) / size:.6f} {w / size:.6f} {h / size:.6f}")
            im.save(out / "images" / split / f"s{i:03d}.jpg")
            (out / "labels" / split / f"s{i:03d}.txt").write_text("\n".join(lines) + "\n")
    data = {s: str((out / "images" / s).resolve()) for s in ("train", "val", "test")} | {"names": {0: "panel"}}
    (out / "data.yaml").write_text(yaml.safe_dump(data))
    return out / "data.yaml"


if __name__ == "__main__":
    print(make(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/smoke_data")))

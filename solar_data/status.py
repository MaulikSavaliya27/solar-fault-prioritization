"""Show which training sets are built and complete.  python -m solar_data.status data"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

SETS = {"thermal_cls": "fault classification", "el_seg": "damage segmentation", "det_rgb": "RGB panel detection",
        "det_thermal": "thermal panel detection"}


def count(index: Path) -> Counter:
    if not index.exists():
        return Counter()
    with open(index, newline="") as f:
        return Counter(r["split"] for r in csv.DictReader(f))


def report(root: Path) -> dict[str, bool]:
    merged, ready = root / "merged", {}
    print(f"{'set':<13}{'used for':<26}{'train':>8}{'val':>8}{'test':>8}  state")
    for name, use in SETS.items():
        n = count(merged / name / "index.csv")
        if name == "det_rgb":  # PVIS-10K is stored next to it
            n += count(merged / "pvis10k_yolo" / "index.csv")
        ready[name] = (merged / f".ready_{name}").exists()
        state = "READY" if ready[name] else "not complete" if n else "not started"
        print(f"{name:<13}{use:<26}{n['train']:>8,}{n['val']:>8,}{n['test']:>8,}  {state}")
    if all(ready.values()):
        print("\nAll data is ready. Next: bash slurm/run_everything.sh")
    else:
        print("\nNot everything is ready. If no data job is running, run: bash download_data.sh"
              "\nModels whose set says READY can already be trained.")
    return ready


if __name__ == "__main__":
    report(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))

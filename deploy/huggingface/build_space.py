"""Collect everything for the Hugging Face Space in one folder: python deploy/huggingface/build_space.py <new folder>

Only example photos whose licence allows it are included; the EL photos have no licence, so they stay out.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {"pvis10k", "ctu", "zenodo_det", "ism", "suas_ir"}  # CC BY 4.0 or MIT, see space/README.md


def build(out: Path, examples: Path = ROOT / "runs/examples", models: Path = ROOT / "models") -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "deploy/huggingface/space").iterdir():
        if f.is_file():
            shutil.copyfile(f, out / f.name)
    shutil.copyfile(ROOT / "LICENSE", out / "LICENSE")
    for d in ("solar_fault", "webapp", "configs"):
        shutil.copytree(ROOT / d, out / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(models, out / "models", ignore=lambda d, names: [n for n in names if not (n.endswith(".pt") or n == "metrics.json")])
    keep = [e for e in json.loads((examples / "examples.json").read_text(encoding="utf-8")) if e["source"] in ALLOWED]
    for e in keep:
        to = out / "runs/examples" / e["file"]
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(examples / e["file"], to)
    (out / "runs/examples/examples.json").write_text(json.dumps(keep), encoding="utf-8")
    return {"photos": len(keep), "files": sum(f.is_file() for f in out.rglob("*")), "MB": round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6)}


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))

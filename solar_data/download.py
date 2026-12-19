"""Download the datasets of the merge plan into data/downloads/ and extract each
archive into its own folder under data/raw/.

Usage:
    python -m solar_data.download --root data --sources all
    python -m solar_data.download --root data --sources ism suas_ir zenodo_det ctu pratt
    python -m solar_data.download --root data --sources pvis10k --pvis-max-stations 5

Sources (key: what, size):
    ism          InfraredSolarModules, thermal crops, 12 classes      ~15 MB   MIT
    suas_ir      sUAS IR fault crops, Zenodo 20860870, 8 classes      small    CC BY 4.0
    zenodo_det   Thermal PV panel detection, Zenodo 16420123          15 MB    CC BY 4.0
    ctu          CTU PV module segmentation (RGB + thermal)           ~700 MB  CC BY 4.0
    pvis10k      PVIS-10K rooftop RGB drone, Zenodo 23886365          large    CC BY 4.0
                 (on a small disk use `python -m solar_data.pvis_stream` instead)
    pratt        EL segmentation benchmark (Pratt et al.), GitHub     ~1 GB    no license file
    multisolsegment  MultiSolSegment EL masks (manual download)       small    check license
    pvel_ad      PVEL-AD EL detection (manual, gated)                 large    research only

Manual sources: put the archive(s) you downloaded into data/downloads/<key>/ and
run this script again with that key; it will extract them safely.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import requests

from .common import download, report_non_data_files, safe_extract

ZENODO = {"suas_ir": "20860870", "zenodo_det": "16420123", "pvis10k": "23886365"}
DIRECT = {
    "ism": "https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip",
    "ctu": "https://imr.ciirc.cvut.cz/uploads/Datasets/PV_module_segmentation_dataset.zip",
}
PRATT_REPO = "https://github.com/TheMakiran/BenchmarkELimages"
PRATT_DIR = "dataset_20221008"  # newest labelled release (29 classes)
MANUAL = {
    "multisolsegment": "Download the files from https://doi.org/10.21948/2587738 (DuraMAT DataHub).",
    "pvel_ad": "Request access at https://github.com/binyisu/PVEL-AD (signed form, institutional email).",
}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def zenodo_files(record: str) -> list[dict]:
    import time
    for attempt in range(5):
        try:
            r = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException as e:
            if attempt == 4:
                raise
            print(f"  Zenodo API problem ({e}); retrying in {15 * (attempt + 1)}s")
            time.sleep(15 * (attempt + 1))
    files = r.json().get("files", [])
    out = []
    for f in files:
        md5 = f.get("checksum", "")
        out.append({
            "name": f["key"],
            "size": f.get("size", 0),
            "md5": md5.split(":", 1)[1] if md5.startswith("md5:") else None,
            "url": f["links"]["self"],
        })
    return out


def extract_all(dl_dir: Path, raw_dir: Path, delete_archives: bool = False) -> None:
    for arc in sorted(dl_dir.iterdir()):
        if arc.name.lower().endswith(ARCHIVE_SUFFIXES):
            stem = arc.name
            for s in ARCHIVE_SUFFIXES:
                if stem.lower().endswith(s):
                    stem = stem[: -len(s)]
                    break
            out = raw_dir / stem.replace(" ", "_")
            print(f"  extracting {arc.name} -> {out}")
            safe_extract(arc, out)
            report_non_data_files(out)
            if delete_archives:
                arc.unlink()
                (dl_dir / f".{arc.name}.extracted").touch()  # remember, so it is not downloaded again
        elif arc.is_file() and not arc.name.endswith(".part"):
            # plain data file (e.g. .npy, .csv): copy as-is
            raw_dir.mkdir(parents=True, exist_ok=True)
            if not (raw_dir / arc.name).exists():
                shutil.copy2(arc, raw_dir / arc.name)


def already_extracted(dl_dir: Path, name: str) -> bool:
    return (dl_dir / f".{name}.extracted").exists()


def get_zenodo(key: str, root: Path, max_files: int | None = None) -> None:
    files = zenodo_files(ZENODO[key])
    total = sum(f["size"] for f in files)
    print(f"  Zenodo {ZENODO[key]}: {len(files)} files, {total / 1e9:.2f} GB")
    if max_files:
        files = files[:max_files]
        print(f"  downloading the first {len(files)} only (--pvis-max-stations)")
    for f in files:
        if already_extracted(root / "downloads" / key, f["name"]):
            continue
        download(f["url"], root / "downloads" / key / f["name"], md5=f["md5"])


def get_pratt(root: Path) -> None:
    """Sparse git checkout of only the newest labelled release. No code in the repo is run.
    Where github.com is blocked: download the repository as a zip elsewhere and put it in downloads/pratt/."""
    manual = root / "downloads" / "pratt"
    if manual.exists() and any(p.name.lower().endswith(ARCHIVE_SUFFIXES) for p in manual.iterdir()):
        extract_all(manual, root / "raw" / "pratt")
        return
    dest = root / "raw" / "pratt" / "BenchmarkELimages"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", PRATT_REPO, str(dest)], check=True)
    # --filter=blob:none fetches the images in this step
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", f"/{PRATT_DIR}/"], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--sources", nargs="+", default=["all"])
    ap.add_argument("--delete-archives", action="store_true",
                    help="delete each archive once extracted (saves disk; it is not downloaded again)")
    ap.add_argument("--pvis-max-stations", type=int, default=None,
                    help="download only the first N PVIS-10K station zips (the full set is large)")
    args = ap.parse_args()

    keys = list(ZENODO) + list(DIRECT) + ["pratt"] + list(MANUAL)
    # "all" leaves out pvis10k: the full set is 31 GB. Use solar_data.pvis_stream for it.
    wanted = [k for k in keys if k != "pvis10k"] if args.sources == ["all"] else args.sources
    for key in wanted:
        if key not in keys:
            raise SystemExit(f"unknown source {key}; choose from {keys}")
    root = args.root
    failed = []
    for key in wanted:
        print(f"\n== {key}")
        dl_dir, raw_dir = root / "downloads" / key, root / "raw" / key
        try:
            if key in ZENODO:
                get_zenodo(key, root, args.pvis_max_stations if key == "pvis10k" else None)
            elif key in DIRECT:
                url = DIRECT[key]
                fname = url.rsplit("/", 1)[1]
                if not already_extracted(dl_dir, fname):
                    download(url, dl_dir / fname)
            elif key == "pratt":
                get_pratt(root)
                continue
            else:
                dl_dir.mkdir(parents=True, exist_ok=True)
                if not any(dl_dir.iterdir()):
                    print(f"  MANUAL: {MANUAL[key]}\n  Then put the files in {dl_dir}/ and re-run with --sources {key}")
                    continue
            extract_all(dl_dir, raw_dir, args.delete_archives)
        except Exception as e:  # keep going with the other sources
            print(f"  FAILED: {e}")
            failed.append(key)
    if failed:
        print(f"\nFailed sources: {failed} (re-run with --sources {' '.join(failed)})")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

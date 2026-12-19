"""Shared helpers: safe downloads, safe archive extraction, hashing, splits, index files.

Downloaded archives are treated as untrusted data:
  * every archive is extracted into its own new, empty folder;
  * members with absolute paths, '..' parts, symlinks or device files are skipped;
  * nothing inside an archive is ever imported or executed.
"""
from __future__ import annotations

import csv
import hashlib
import os
import random
import shutil
import stat
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- download
def ca_bundle(url: str):
    """Value for requests' `verify`. Certificates are always checked. For a server that does not send its complete
    chain, the missing certificate is in certs/<host>.pem and is added to the normal trusted ones."""
    import tempfile
    from urllib.parse import urlparse

    import requests

    extra = Path(__file__).parent / "certs" / f"{urlparse(url).hostname}.pem"
    if not extra.exists():
        return True
    trusted = Path(os.environ.get("REQUESTS_CA_BUNDLE") or requests.certs.where())
    bundle = Path(tempfile.mkdtemp(prefix="ca_")) / "bundle.pem"
    bundle.write_bytes(trusted.read_bytes() + b"\n" + extra.read_bytes())
    return str(bundle)


def download(url: str, dest: Path, md5: str | None = None, chunk: int = 1 << 20, retries: int = 8) -> Path:
    """Download url to dest. Resumes after dropped connections (HTTP Range), retries
    with back-off, checks the byte count, and verifies md5 when given."""
    import time

    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or file_md5(dest) == md5):
        print(f"  [skip] {dest.name} already downloaded")
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    verify = ca_bundle(url)
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, stream=True, headers=headers, timeout=(30, 120), verify=verify) as r:
                if r.status_code != 416:  # 416 = nothing left to fetch
                    r.raise_for_status()
                    mode = "ab" if (have and r.status_code == 206) else "wb"
                    done = have if mode == "ab" else 0
                    length = r.headers.get("Content-Length")
                    total = int(length) + done if length else 0
                    step, next_report = max(total // 20, 50_000_000), done
                    with open(part, mode) as f:
                        for block in r.iter_content(chunk):
                            f.write(block)
                            done += len(block)
                            if done >= next_report:  # a line every ~5%, not per MB
                                print(f"  {dest.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", flush=True)
                                next_report = done + step
                    if total and done < total:
                        raise IOError(f"connection closed early ({done} of {total} bytes)")
            if md5 and file_md5(part) != md5:
                part.unlink()
                raise IOError("md5 mismatch, downloading again")
            part.replace(dest)
            return dest
        except (requests.RequestException, IOError) as e:
            if attempt == retries or "CERTIFICATE_VERIFY_FAILED" in str(e):  # waiting does not repair a certificate
                raise
            wait = min(300, 10 * 2 ** (attempt - 1))
            print(f"  download problem ({e}); retry {attempt}/{retries - 1} in {wait}s", flush=True)
            time.sleep(wait)
    return dest


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- extraction
def _safe_member(name: str) -> bool:
    p = Path(name)
    if p.is_absolute() or name.startswith(("/", "\\")):
        return False
    if any(part in ("..",) for part in p.parts):
        return False
    if p.parts and p.parts[0] == "__MACOSX":
        return False
    if p.name in (".DS_Store",) or p.name.startswith("._"):
        return False
    return True


def safe_extract(archive: Path, out_dir: Path) -> Path:
    """Extract archive into out_dir (must be new or empty). Returns out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"  [skip] {archive.name} already extracted")
        return out_dir
    if any(out_dir.iterdir()):
        raise RuntimeError(f"{out_dir} is not empty; refusing to extract into it")
    root = out_dir.resolve()
    skipped = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                mode = (info.external_attr >> 16) & 0xFFFF
                if not _safe_member(info.filename) or stat.S_ISLNK(mode):
                    skipped += 1
                    continue
                target = (out_dir / info.filename).resolve()
                if not str(target).startswith(str(root)):
                    skipped += 1
                    continue
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.chmod(target, 0o644)  # never keep executable bits
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if not (m.isfile() or m.isdir()) or not _safe_member(m.name):
                    skipped += 1
                    continue
                target = (out_dir / m.name).resolve()
                if not str(target).startswith(str(root)):
                    skipped += 1
                    continue
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.chmod(target, 0o644)
    else:
        raise RuntimeError(f"{archive} is not a zip or tar archive")
    if skipped:
        print(f"  skipped {skipped} unsafe or junk archive members")
    marker.touch()
    return out_dir


def report_non_data_files(folder: Path) -> None:
    """List files that are not images/labels so they can be inspected by hand (never run them)."""
    ok = IMG_EXT | {".txt", ".json", ".xml", ".csv", ".yaml", ".yml", ".npy", ".md", ".npz"}
    odd = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() not in ok and p.name != ".extracted"]
    if odd:
        print(f"  NOTE: {len(odd)} non-data files in {folder} (inspect, do not execute), e.g.:")
        for p in odd[:8]:
            print("    ", p.relative_to(folder))


# --------------------------------------------------------------------------- images
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def canonical_phash(img: Image.Image) -> str:
    """Perceptual hash that is the same for an image and its flips/180 rotation.

    Several datasets ship flipped/rotated copies as 'augmentation'; this lets us
    group them so a copy never lands in train while its original is in test.
    """
    import imagehash

    g = img.convert("L")
    variants = [g, g.transpose(Image.FLIP_LEFT_RIGHT), g.transpose(Image.FLIP_TOP_BOTTOM), g.transpose(Image.ROTATE_180)]
    return min(str(imagehash.phash(v)) for v in variants)


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard-link when possible (no extra disk space), else copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def save_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


# --------------------------------------------------------------------------- splits
def assign_splits(rows: list[dict], ratios=(0.8, 0.1, 0.1), seed: int = 0, stratify: str | None = "label") -> None:
    """Fill row['split'] where empty, keeping every row of one 'group' in the same split.

    Rows that already carry a split (a source's official test set) keep it, and
    their whole group follows them. Splitting is done per source, stratified by
    the group's majority label when `stratify` is given.
    """
    rng = random.Random(seed)
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    # groups with a preset split: propagate
    free: dict[tuple, list[str]] = defaultdict(list)
    for g, members in by_group.items():
        # if a group spans several official splits, the whole group goes to the
        # strictest one (test > val > train) so held-out sets keep every image and train gives up the overlap
        presets = {m.get("split") for m in members if m.get("split")}
        preset = next((s for s in ("test", "val", "train") if s in presets), "")
        if preset:
            for m in members:
                m["split"] = preset
        else:
            key = (members[0]["source"], members[0].get(stratify, "") if stratify else "")
            free[key].append(g)
    for key, groups in free.items():
        rng.shuffle(groups)
        n = len(groups)
        n_test = max(1, round(n * ratios[2])) if n >= 3 else 0
        n_val = max(1, round(n * ratios[1])) if n >= 3 else 0
        for i, g in enumerate(groups):
            s = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            for m in by_group[g]:
                m["split"] = s


def merge_duplicate_groups(rows: list[dict], hash_key: str = "phash") -> int:
    """Rows with identical canonical hash share one group. Cross-source duplicates are
    dropped (the first source listed wins). Returns number of dropped rows."""
    parent: dict[str, str] = {}

    def find(g: str) -> str:
        parent.setdefault(g, g)
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    first_group: dict[str, str] = {}
    first_source: dict[str, str] = {}
    keep, dropped = [], 0
    for r in rows:
        h = r[hash_key]
        if h in first_group:
            if first_source[h] != r["source"]:
                dropped += 1
                continue
            parent[find(r["group"])] = find(first_group[h])  # union: whole groups merge
        else:
            first_group[h] = r["group"]
            first_source[h] = r["source"]
        keep.append(r)
    for r in keep:
        r["group"] = find(r["group"])
    rows[:] = keep
    return dropped


def write_index(rows: list[dict], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[dict], by=("source", "split")) -> None:
    counts: dict[tuple, int] = defaultdict(int)
    for r in rows:
        counts[tuple(r[k] for k in by)] += 1
    for k in sorted(counts):
        print("   ", " / ".join(k), counts[k])


def norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def to_uint8_rgb(arr: np.ndarray) -> Image.Image:
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        lo, hi = float(a.min()), float(a.max())
        a = ((a - lo) / (hi - lo + 1e-9) * 255).astype(np.uint8)
    if a.ndim == 2:
        return Image.fromarray(a, "L").convert("RGB")
    if a.shape[-1] == 1:
        return Image.fromarray(a[..., 0], "L").convert("RGB")
    return Image.fromarray(a[..., :3], "RGB")

import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from solar_data import pvis_stream
from solar_fault.detect import eval_groups

REPO = Path(__file__).resolve().parent.parent
STATIONS = ["train_009", "train_010", "train_029", "train_033", "test_004", "test_024"]


def station_zip(images=2) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        meta = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "pv_panel"}]}
        for i in range(images):
            b = io.BytesIO()
            Image.effect_noise((400, 300), 60).convert("RGB").save(b, "JPEG")
            z.writestr(f"train/x/images/{i}.jpg", b.getvalue())
            meta["images"].append({"id": i, "file_name": f"{i}.jpg"})
            meta["annotations"].append({"image_id": i, "category_id": 1, "bbox": [100, 60, 200, 120]})
        z.writestr("train/x/instances.json", json.dumps(meta))
    return buf.getvalue()


@pytest.fixture
def stream(tmp_path, monkeypatch):
    blobs = {f"PVDataset_{s}.zip": station_zip() for s in STATIONS}
    fetched = []

    def fake_download(url, dest, md5=None):
        fetched.append(dest.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blobs[dest.name])
        return dest

    monkeypatch.setattr(pvis_stream, "zenodo_files",
                        lambda _: [{"name": n, "size": len(b), "md5": None, "url": n} for n, b in blobs.items()])
    monkeypatch.setattr(pvis_stream, "download", fake_download)
    out = tmp_path / "data/merged/pvis10k_yolo"

    def run(*extra):
        fetched.clear()
        monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path / "data"), "--out", str(out), "--max-side", "200", *extra])
        pvis_stream.main()
    return run, out, fetched


def test_official_splits(stream):
    run, out, fetched = stream
    run()
    got = {s: {p.name.split("__")[1] for p in (out / "images" / s).iterdir()} for s in ("train", "val", "test")}
    assert got == {"train": {"PVDataset_train_009", "PVDataset_train_033"}, "val": {"PVDataset_train_010", "PVDataset_train_029"},
                   "test": {"PVDataset_test_004", "PVDataset_test_024"}}
    label = next((out / "labels/test").iterdir()).read_text().split()
    assert [float(v) for v in label] == pytest.approx([0, 0.5, 0.4, 0.5, 0.4])
    run()
    assert fetched == []  # finished stations are never downloaded again


def test_val_station_must_be_official_train():
    with pytest.raises(SystemExit):
        pvis_stream.station_splits(["PVDataset_test_004.zip"], ["004"])
    with pytest.raises(SystemExit):
        pvis_stream.station_splits(["other.zip"], [])


def test_budget_holds_on_every_resubmit(stream):
    run, out, fetched = stream
    run("--max-stations", "1")
    budget = pvis_stream.dir_size(out) * 2.5 / 1e9
    with pytest.raises(SystemExit):
        run("--budget-gb", str(budget))
    size = pvis_stream.dir_size(out)
    assert size <= budget * 1e9
    for _ in range(2):
        with pytest.raises(SystemExit):
            run("--budget-gb", str(budget))
        assert fetched == [] and pvis_stream.dir_size(out) == size


def test_changed_settings_are_refused(stream):
    run, _, _ = stream
    run("--max-stations", "1")
    with pytest.raises(SystemExit, match="other settings"):
        run("--max-side", "100")


def test_dir_size_counts_hard_links_once(tmp_path):
    (tmp_path / "a").write_bytes(b"x" * 1000)
    os.link(tmp_path / "a", tmp_path / "b")
    assert pvis_stream.dir_size(tmp_path) == 1000


def test_eval_groups(tmp_path):
    for n in ("pvis10k__PVDataset_test_004__a.jpg", "pvis10k__PVDataset_test_024__a.jpg", "ctu__a.jpg"):
        (tmp_path / n).touch()
    g = eval_groups({"test": [str(tmp_path)]}, "test")
    assert {k: len(v) for k, v in g.items()} == {"all": 3, "pvis_cross_city": 1, "pvis_within_city": 1}


# run_all.sh with a stand-in for python that records calls and creates the outputs
FAKE = r'''#!/usr/bin/env bash
echo "$*" >> calls.log
case "$*" in
  *"--sources ism"*) for k in ism suas_ir zenodo_det ctu; do mkdir -p data/raw/$k/x; touch data/raw/$k/x/.extracted; done ;;
  *"--sources pratt"*) [ -f fail_pratt ] && exit 1; mkdir -p data/raw/pratt ;;
  *merge_thermal_cls*) mkdir -p data/merged/thermal_cls; touch data/merged/thermal_cls/index.csv ;;
  *merge_el_seg*) mkdir -p data/merged/el_seg; echo built >> data/merged/el_seg/index.csv ;;
  *pvis_stream*) [ -f fail_pvis ] && exit 1 ;;
  *merge_detection*) mkdir -p data/merged/det_rgb data/merged/det_thermal; touch data/merged/det_{rgb,thermal}/data.yaml ;;
esac
exit 0
'''


def test_run_all_rebuild_and_failures(tmp_path):
    shutil.copy(REPO / "run_all.sh", tmp_path)
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    (tmp_path / "fake.sh").write_text(FAKE, newline="\n")
    (tmp_path / "fake.sh").chmod(0o755)

    def run():
        (tmp_path / "calls.log").write_text("")
        r = subprocess.run([shutil.which("bash"), "run_all.sh"], cwd=tmp_path, env={**os.environ, "PYTHON": "./fake.sh"},
                           capture_output=True, text=True)
        return r, (tmp_path / "calls.log").read_text()

    r, calls = run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "merge_el_seg" in calls and "--max-side 1600 --budget-gb 7 --data-limit-gb 15" in calls
    r, calls = run()
    assert r.returncode == 0 and "merge_el_seg" not in calls
    (tmp_path / "data/raw/multisolsegment").mkdir(parents=True)
    (tmp_path / "fail_pratt").touch()  # a failed download must not replace the existing set
    r, calls = run()
    assert r.returncode == 1 and "merge_el_seg" not in calls
    marks = lambda: {p.name[7:] for p in (tmp_path / "data/merged").glob(".ready_*")}
    assert marks() == {"thermal_cls", "det_rgb", "det_thermal"}  # a blocked download holds back only its own model
    (tmp_path / "fail_pratt").unlink()
    r, calls = run()
    assert r.returncode == 0 and "merge_el_seg" in calls
    (tmp_path / "fail_pvis").touch()
    r, calls = run()
    assert r.returncode == 1 and "pvis10k" in r.stdout and "ALL DONE" not in r.stdout
    assert marks() == {"thermal_cls", "el_seg", "det_thermal"}


def test_status(tmp_path, capsys):
    from solar_data.status import report
    for name, splits in {"thermal_cls": "train train val", "det_rgb": "train", "pvis10k_yolo": "train test"}.items():
        (tmp_path / "merged" / name).mkdir(parents=True)
        (tmp_path / "merged" / name / "index.csv").write_text("\n".join(["split", *splits.split()]) + "\n")
    (tmp_path / "merged/.ready_thermal_cls").touch()
    assert report(tmp_path) == {"thermal_cls": True, "el_seg": False, "det_rgb": False, "det_thermal": False}
    rows = {l.split()[0]: l.split() for l in capsys.readouterr().out.splitlines() if l}
    assert rows["thermal_cls"][-4:] == ["2", "1", "0", "READY"] and rows["det_rgb"][-5:] == ["2", "0", "1", "not", "complete"]


def test_pratt_zip_added_by_hand(tmp_path, monkeypatch):
    from solar_data import download
    monkeypatch.setattr(download.subprocess, "run", lambda *a, **k: pytest.fail("must not use git"))
    (tmp_path / "downloads/pratt").mkdir(parents=True)
    with zipfile.ZipFile(tmp_path / "downloads/pratt/BenchmarkELimages-main.zip", "w") as z:
        z.writestr("BenchmarkELimages-main/dataset_20221008/el_images_train/a.png", b"x")
    download.get_pratt(tmp_path)
    assert next((tmp_path / "raw/pratt").rglob("dataset_20221008")).is_dir()


def test_certificates_are_always_checked(tmp_path, monkeypatch):
    import requests
    from solar_data import common
    assert common.ca_bundle("https://zenodo.org/x") is True
    bundle = Path(common.ca_bundle("https://imr.ciirc.cvut.cz/x")).read_bytes()
    assert bundle.startswith(Path(requests.certs.where()).read_bytes()) and b"GEANT TLS RSA 1 (valid" in bundle
    calls = []

    def bad(*a, **k):
        calls.append(k["verify"])
        raise requests.exceptions.SSLError("CERTIFICATE_VERIFY_FAILED")
    monkeypatch.setattr(requests, "get", bad)
    with pytest.raises(requests.exceptions.SSLError):
        common.download("https://zenodo.org/x", tmp_path / "x")
    assert calls == [True]  # no pointless waiting, and no second try without the check

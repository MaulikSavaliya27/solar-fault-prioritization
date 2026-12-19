import csv
import sys

import pytest
import yaml
from PIL import Image

from solar_data import merge_detection, merge_thermal_cls


def noise(path, size=(64, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.effect_noise(size, 60).convert("RGB").save(path)


def test_thermal_detection_names_and_repeats(tmp_path, monkeypatch):
    raw = tmp_path / "raw/zenodo_det"
    for split, names in {"train": "abcdefgh", "val": "ij", "test": "kl"}.items():
        for n in names:
            noise(raw / split / "images" / f"{n}.jpg")
            (raw / split / "labels").mkdir(exist_ok=True)
            (raw / split / "labels" / f"{n}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    for kind, ext in (("images", "jpg"), ("labels", "txt")):  # 'a' is also shipped in test
        (raw / "test" / kind / f"a.{ext}").write_bytes((raw / "train" / kind / f"a.{ext}").read_bytes())
    noise(raw / "val/images/b.jpg")  # same name as a train image, different picture
    (raw / "val/labels/b.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "--out", str(tmp_path / "m"), "--sets", "det_thermal"])
    merge_detection.main()
    out = tmp_path / "m/det_thermal"
    assert yaml.safe_load((out / "data.yaml").read_text())["names"] == {0: "panel"}
    rows = list(csv.DictReader(open(out / "index.csv")))
    files = [p for p in (out / "images").rglob("*.jpg")]
    assert len(rows) == len(files) == 13
    assert [r["split"] for r in rows if "__a.jpg" in r["path"]] == ["test"]
    assert len({r["split"] for r in rows if "__b" in r["path"]}) == 1


def test_numbered_suas_classes(tmp_path, monkeypatch):
    for k in range(1, 9):
        noise(tmp_path / f"raw/suas_ir/set/{k}/{k}_1.jpg")
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path), "--out", str(tmp_path / "m"), "--sources", "suas_ir"])
    merge_thermal_cls.main()
    got = {r["orig_label"]: r["label"] for r in csv.DictReader(open(tmp_path / "m/index.csv"))}
    assert got == {"1": "single_cell_hotspot", "2": "multi_cell_hotspot", "3": "substring_bypass_diode", "4": "module_offline",
                   "5": "multi_substring", "6": "substring_bypass_diode", "7": "module_offline", "8": "normal"}


def test_ctu_layout(tmp_path):
    base = tmp_path / "raw/ctu/set"
    quad = "0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3"
    other = "0 0.6 0.6 0.8 0.6 0.8 0.8 0.6 0.8"
    for part, names in {"RGB/yolo/modules": ["frame1", "C_frame2", "photo"], "THERMO/yolo/termo": ["DJI_20220610101051_0047_T"]}.items():
        for n in names:
            noise(base / part / "images_all" / f"{n}.jpg")
            lab = base / part / "annotations_yolo" / f"{n}.txt"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text(f"{quad}\n{quad}\n{quad} {other}\n{other} 0\n")  # repeated, joined, and a stray class
        (base / part / "dataset.yaml").write_text("names:\n  0: module\n")
    noise(base / "RGB/yolo/modules/images_all/unlabelled.jpg")
    items = {i.image.stem: i for i in merge_detection.load_source("ctu", tmp_path)}
    assert len(items) == 4 and all(len(i.boxes) == 2 for i in items.values())
    assert items["frame1"].group == items["C_frame2"].group != items["photo"].group
    assert [n for n, i in items.items() if merge_detection.looks_thermal(i.image.relative_to(tmp_path))
            and "THERMO" in str(i.image)] == ["DJI_20220610101051_0047_T"]
    for f in base.rglob("*.txt"):
        f.unlink()
    with pytest.raises(SystemExit, match="no labels"):  # never continue without a dataset that is there
        merge_detection.load_source("ctu", tmp_path)

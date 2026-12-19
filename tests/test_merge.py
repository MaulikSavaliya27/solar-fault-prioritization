import csv
import sys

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

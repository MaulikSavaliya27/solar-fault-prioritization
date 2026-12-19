import io
import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from solar_fault import pipeline, score
from solar_fault.models import UNetResNet34, build_classifier

RULES = score.load_rules()


def test_priority_rules():
    p = score.priority("module_offline", None, RULES)
    assert p["score"] == pytest.approx(100 * (0.5 * 0.85 + 0.3) / 0.8, abs=0.1) and p["band"] == "urgent"
    assert score.priority("single_cell_hotspot", None, RULES)["score"] == 45  # safety floor
    assert score.priority("normal", None, RULES)["score"] == 0
    with pytest.raises(ValueError):
        score.priority("crack", None, RULES)  # EL faults need a measured area
    assert all(f in pipeline.Pipeline("none").advice for f in RULES["faults"])


def test_worsening_raises_the_score():
    now = ("dark_inactive", 0.4)
    worse = score.worsening(("dark_inactive", 0.1), now, 365, RULES)
    assert worse == pytest.approx(0.3 * 0.3 / 0.8)
    assert score.worsening(now, ("dark_inactive", 0.1), 365, RULES) == 0
    stable, growing = (score.priority(*now, RULES, w)["score"] for w in (0, 1))
    assert growing > stable


def test_ranking_measures():
    assert score.ndcg([3, 2, 1, 0]) == 1 and score.ndcg([0, 1, 2, 3]) < 0.7
    assert score.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1)
    assert score.spearman([1, 2, 2, 3], [4, 3, 3, 1]) == pytest.approx(-1)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from webapp import app as web
    torch.manual_seed(0)
    c = ["normal", "module_offline"]
    m = build_classifier("resnet18", 2)
    torch.nn.init.zeros_(m.fc.weight); m.fc.bias.data = torch.tensor([0.0, 3.0])  # always answers module_offline
    torch.save({"model": m.state_dict(), "arch": "resnet18", "classes": c, "size": [40, 24]}, tmp_path / "classifier.pt")
    u = UNetResNet34(4)
    torch.nn.init.zeros_(u.head.weight); u.head.bias.data = torch.tensor([-5.0, 5.0, -5.0, -5.0])  # all dark
    torch.save({"model": u.state_dict(), "classes": ["crack", "dark_inactive", "busbar", "non_cell"], "size": 64}, tmp_path / "segmenter.pt")
    monkeypatch.setattr(web, "pipe", pipeline.Pipeline(tmp_path))
    return TestClient(web.app)


def png(w=30, h=50):
    b = io.BytesIO()
    Image.fromarray(np.full((h, w), 120, np.uint8)).save(b, "PNG")
    return b.getvalue()


def test_web_analysis(client):
    assert "Solar fault prioritization" in client.get("/").text
    assert client.get("/api/health").json()["modes"] == {"thermal_field": False, "thermal_module": True, "el_cell": True, "rgb": False}
    r = client.post("/api/analyze", files={"file": ("a.png", png())}, data={"mode": "thermal_module"}).json()
    assert [(f["rank"], f["fault"], f["band"]) for f in r["faults"]] == [(1, "module_offline", "urgent")]
    r = client.post("/api/analyze", files={"file": ("a.png", png())}, data={"mode": "el_cell"}).json()
    assert r["faults"][0]["fault"] == "dark_inactive" and r["faults"][0]["area"] == 1


def test_web_comparison_with_earlier_report(client):
    first = client.post("/api/analyze", files={"file": ("a.png", png())}, data={"mode": "thermal_module"}).json()
    healthy = {**first, "faults": []}
    for old, prev in ((first, "module_offline"), (healthy, "normal")):
        r = client.post("/api/analyze", files={"file": ("a.png", png()), "previous": ("r.json", json.dumps(old))},
                        data={"mode": "thermal_module", "days": "365"}).json()
        assert r["faults"][0]["previous"] == prev
        assert (r["faults"][0]["worsening"] > 0) == (prev == "normal")


def test_web_rejects_bad_input(client):
    def post(content, mode="thermal_module", **files):
        return client.post("/api/analyze", files={"file": ("a.png", content), **files}, data={"mode": mode}).status_code
    assert post(b"not an image") == 400
    assert post(png(), "other") == 400
    assert post(png(), "thermal_field") == 503
    assert post(png(5, 5)) == 400
    assert post(b"x" * 20_000_001) == 413
    assert post(png(), previous=("r.json", b"{broken")) == 400
    assert post(png(), previous=("r.json", b"[1]")) == 400
    assert post(png(), previous=("r.json", json.dumps({"mode": "thermal_module", "width": 1, "height": 1}))) == 400

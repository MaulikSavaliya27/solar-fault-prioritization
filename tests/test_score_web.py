import io
import json

import numpy as np
import pytest
import torch
import yaml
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


def test_web_page_files(client):
    page = client.get("/").text
    for f in ("static/style.css", "static/page.js"):
        assert f in page and client.get("/" + f).status_code == 200
    assert client.get("/static/../app.py").status_code == 404


def test_web_gives_guesses_masks_and_steps(client):
    r = client.post("/api/analyze", files={"file": ("a.png", png())}, data={"mode": "thermal_module"}).json()
    assert r["guesses"][0]["fault"] == "module_offline" and r["panel_state"] == ["fault"] and r["steps"]
    r = client.post("/api/analyze", files={"file": ("a.png", png())}, data={"mode": "el_cell"}).json()
    raw = __import__("base64").b64decode(r["masks"]["dark_inactive"].split(",")[1])
    assert Image.open(io.BytesIO(raw)).size == (64, 64)


def test_web_reports_faults_that_are_gone(client):
    now = client.post("/api/analyze", files={"file": ("a.png", png())}, data={"mode": "el_cell"}).json()
    old = {**now, "faults": now["faults"] + [{**now["faults"][0], "fault": "crack"}]}
    r = client.post("/api/analyze", files={"file": ("a.png", png()), "previous": ("r.json", json.dumps(old))}, data={"mode": "el_cell"}).json()
    assert [f["fault"] for f in r["fixed"]] == ["crack"]


def test_web_planner_scores(client):
    ask = lambda **b: client.post("/api/score", json=b)
    rules = client.get("/api/planner").json()
    assert "crack" in rules["faults"] and "normal" not in rules["faults"]
    for fault, r in rules["faults"].items():  # with our own weights the planner gives the normal score
        area = .2 if r["area"] is None else r["area"]
        assert ask(items=[{"fault": fault, "area": area}], weights=rules["weights"]).json()[0]["score"] == score.priority(fault, area, RULES)["score"]
    one = [{"fault": "single_cell_hotspot", "area": .017}]
    w = {"severity": 5, "area": 100, "worsening": 0}
    assert ask(items=one, weights=w).json()[0]["score"] == 45 and ask(items=one, weights=w, safety=False).json()[0]["score"] < 10
    r = ask(items=[{"fault": "soiling", "area": .5, "previous": {"fault": "normal", "area": 0}, "days": 90}]).json()[0]
    assert sum(r["parts"].values()) == pytest.approx(r["score"], abs=.2) and r["parts"]["worsening"] > 0
    for bad in ({"items": [{"fault": "x", "area": 1}]}, {"items": [{"fault": "soiling", "area": 5}]}, {"items": one, "weights": {"severity": -1, "area": 1, "worsening": 0}}, {}):
        assert ask(**bad).status_code == 400


def test_web_examples(client, tmp_path, monkeypatch):
    from webapp import app as web
    monkeypatch.setattr(web, "EXAMPLES", tmp_path)
    assert client.get("/api/examples").json() == []
    (tmp_path / "a.png").write_bytes(png())
    (tmp_path / "examples.json").write_text(json.dumps([{"mode": "el_cell", "file": "a.png", "source": "s", "original": "secret name"}]))
    assert client.get("/api/examples").json() == [{"id": 0, "mode": "el_cell", "file": "a.png", "source": "s", "true_panels": 0}]
    assert client.get("/api/examples/0/file").content == png()
    assert [client.get(f"/api/examples/{x}").status_code for x in ("0/mask", "1/file", "0/original")] == [404] * 3


def test_photo_type_guess(client):
    colour = io.BytesIO()
    Image.fromarray(np.dstack([np.full((300, 400), v, np.uint8) for v in (40, 90, 160)])).save(colour, "PNG")
    ask = lambda content: client.post("/api/guess", files={"file": ("a.png", content)}).json()["mode"]
    assert (ask(colour.getvalue()), ask(png(24, 40)), ask(png(300, 300))) == ("rgb", "thermal_module", "el_cell")


def test_every_fault_has_complete_advice():
    advice = yaml.safe_load((score.CONFIGS / "advice.yaml").read_text(encoding="utf-8"))
    assert set(advice) == set(RULES["faults"])
    for fault, r in RULES["faults"].items():
        assert set(r) == {"severity", "area", "floor", "why"}, fault
    for fault, a in advice.items():  # an unquoted comma in the file cuts a sentence off
        assert set(a) == {"action", "check"} and all(v.endswith(".") for v in a.values()), fault


def test_preview_shows_files_the_browser_cannot(client):
    buf = io.BytesIO()
    Image.new("L", (40, 30), 90).save(buf, "TIFF")
    r = client.post("/api/preview", files={"file": ("a.tif", buf.getvalue())})
    assert r.status_code == 200 and Image.open(io.BytesIO(r.content)).format == "JPEG"
    assert client.post("/api/preview", files={"file": ("a.tif", b"no photo")}).status_code == 400


def test_hosted_version_leaves_out_photos_without_a_licence(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_space", score.CONFIGS.parent / "deploy/huggingface/build_space.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    ex, models = tmp_path / "ex", tmp_path / "models"
    ex.mkdir(), models.mkdir()
    (models / "classifier.pt").write_bytes(b"x"), (models / "notes.txt").write_bytes(b"x")
    (ex / "a.jpg").write_bytes(b"x"), (ex / "el.png").write_bytes(b"x")
    (ex / "examples.json").write_text(json.dumps([{"mode": "rgb", "file": "a.jpg", "source": "ctu"}, {"mode": "el_cell", "file": "el.png", "source": "CSIR"}]))
    assert tool.build(tmp_path / "out", ex, models)["photos"] == 1
    out = tmp_path / "out"
    assert (out / "app.py").exists() and (out / "webapp/static/vendor/gradio-client.js").exists() and (out / "models/classifier.pt").exists()
    assert not (out / "runs/examples/el.png").exists() and not (out / "models/notes.txt").exists()
    with pytest.raises(SystemExit):  # never overwrites
        tool.build(out, ex, models)

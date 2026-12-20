import json

import numpy as np
import pytest
import torch
import yaml

from solar_fault import classify, segment
from solar_fault.detect import restore_checkpoint
from solar_fault.make_smoke_data import make_classification, make_segmentation


def config(tmp_path, name, **kw):
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump({"name": name, "lr": 0.001, "warmup_epochs": 0, "pretrained": False, "data": str(tmp_path / "d"), **kw}))
    return p


@pytest.fixture(params=["classify", "segment"])
def job(request, tmp_path):
    if request.param == "classify":
        make_classification(tmp_path / "d", 16)
        return classify, lambda n, e: config(tmp_path, n, arch="resnet18", size=[40, 24], batch=16, epochs=e), tmp_path / "runs"
    make_segmentation(tmp_path / "d", 8, 64 * 2)
    return segment, lambda n, e: config(tmp_path, n, size=64, batch=4, epochs=e), tmp_path / "runs"


def test_resume_equals_uninterrupted_run(job):
    mod, cfg, runs = job
    mod.train(cfg("whole", 3), runs)
    with pytest.raises(SystemExit) as e:
        mod.train(cfg("split", 3), runs, stop_after=1)
    assert e.value.code == 75 and not (runs / "split/.complete").exists()
    mod.train(cfg("split", 3), runs)
    rows = [(runs / n / "history.csv").read_text().splitlines() for n in ("whole", "split")]
    loss = [[float(r.split(",")[1]) for r in x[1:]] for x in rows]
    assert len(loss[1]) == 3 and loss[0] == pytest.approx(loss[1], rel=1e-3)
    r = mod.evaluate(cfg("split", 3), runs, "test")
    assert json.loads((runs / "split/metrics_test.json").read_text()) == r
    before = (runs / "split/best.pt").stat().st_mtime_ns
    mod.train(cfg("split", 3), runs)  # finished: nothing happens
    assert (runs / "split/best.pt").stat().st_mtime_ns == before


def test_incomplete_data_is_refused(tmp_path):
    p = config(tmp_path, "x", arch="resnet18", size=[40, 24], batch=4, epochs=1, needs=str(tmp_path / ".ready"))
    with pytest.raises(SystemExit) as e:
        classify.train(p, tmp_path / "runs")
    assert e.value.code == 78


def test_f1_matches_hand_calculation():
    y, p = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 0, 1, 1, 1, 0])
    m = classify.scores(classify.confusion(y, p, 3), ["a", "b", "c"])
    assert m["per_class"]["a"]["f1"] == pytest.approx(2 / 3)
    assert m["per_class"]["b"]["f1"] == pytest.approx(0.8)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0) / 3) and m["accuracy"] == pytest.approx(4 / 6)


def test_iou_matches_hand_calculation():
    class Fixed(torch.nn.Module):
        def forward(self, x):
            out = torch.full((len(x), 2, 4, 4), -1.0)
            out[:, 0, :2] = 1  # predicts the top half as class 0
            return out
    y = torch.zeros(1, 4, 4, dtype=torch.uint8)
    y[0, 1:3] = 1  # truth: the middle two rows
    c = segment.counts(Fixed(), torch.zeros(1, 4, 4, dtype=torch.uint8), y, 2, torch.device("cpu"))
    m = segment.iou(c, ["crack", "busbar"])
    assert m["iou"] == {"crack": pytest.approx(4 / 12)} and m["miou"] == pytest.approx(1 / 3)


def test_damaged_checkpoint_is_restored(tmp_path):
    last = tmp_path / "last.pt"
    torch.save({"epoch": 4}, tmp_path / "last.bak")
    last.write_bytes(b"half a file")
    restore_checkpoint(last)
    assert torch.load(last)["epoch"] == 4


def test_unsure_crack_model_gets_a_lower_limit():
    class Unsure(torch.nn.Module):  # finds every crack pixel, but only with probability 0.3
        def forward(self, x):
            return torch.where(x[:, :1] > x.mean(), torch.logit(torch.tensor(0.3)), torch.logit(torch.tensor(0.02)))
    y = torch.zeros(2, 32, 32, dtype=torch.uint8)
    y[:, 5] = 1
    x, dev = y * 200, torch.device("cpu")
    cuts = segment.best_cuts(Unsure(), x, y, 1, dev)
    assert segment.iou(segment.counts(Unsure(), x, y, 1, dev), ["crack"])["iou"]["crack"] == 0
    assert cuts[0] < 0.3 and segment.iou(segment.counts(Unsure(), x, y, 1, dev, cuts=cuts), ["crack"])["iou"]["crack"] == 1
    assert segment.rare_class_weights(y, 1).item() == pytest.approx(31 ** 0.5)

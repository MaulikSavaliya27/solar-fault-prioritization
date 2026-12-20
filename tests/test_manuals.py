import json

import numpy as np
import pytest

from solar_fault import manuals, pipeline
from solar_fault.score import load_rules

SHOWN = [{"doc": "a", "page": 3, "text": "Keep the water pressure below 0.5 MPa."}, {"doc": "b", "page": 9, "text": "Wear gloves."}]


def answer(text, sources):
    return json.dumps({"steps": [{"text": text, "sources": sources}]})


def test_config_is_complete():
    cfg = manuals.load_config()
    assert set(cfg["queries"]) == set(load_rules()["faults"]) - {"normal"}
    assert all(d in cfg["documents"] and not cfg["documents"][d].get("optional") for q in cfg["questions"] for d in q["pages"])


def test_passages_keep_every_word():
    words = [str(i) for i in range(500)]
    parts = manuals.split_page(" ".join(words))
    assert all(len(p.split()) <= 170 for p in parts) and {w for p in parts for w in p.split()} == set(words)
    assert manuals.split_page("Chapter 4") == []


def test_retrieval_scores():
    items = [{"doc": "a", "page": p, "text": t} for p, t in ((1, "clean the glass"), (1, "glass glass"), (2, "test the diode"), (3, "fuse box"))]
    r = manuals.retrieval_scores(items, [{"q": "diode", "pages": {"a": [2]}}, {"q": "glass", "pages": {"a": [3]}}], lambda q: manuals.bm25(items, q))
    assert r["ranks"] == [1, 3] and r["recall@1"] == 0.5 and r["recall@3"] == 1 and r["mrr@10"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("raw", ["no json", "{}", answer("", [1]), answer("Wear gloves", []), answer("Wear gloves", [3]),
                                 answer("Wear gloves", [True]), answer("Use 0.7 MPa", [1]), answer("Use 0.5 MPa", [2])])
def test_unsupported_answers_are_refused(raw):
    with pytest.raises(ValueError):
        manuals.check_answer(raw, SHOWN)


def test_advice_is_retried_then_given_up():
    replies, seen = iter(["nonsense", "Sure: " + answer("Wear gloves", [2])]), []
    write = lambda chat: seen.append(len(chat)) or next(replies)
    a = manuals.write_advice("soiling", "dirt", SHOWN, {"a": "A", "b": "B"}, write)
    assert a == {"steps": [{"text": "Wear gloves", "sources": [1]}], "sources": [{"title": "B", "page": 9}]} and seen == [1, 3]
    assert "failed" in manuals.write_advice("soiling", "dirt", SHOWN, {"a": "A", "b": "B"}, lambda c: "nonsense")


def test_web_app_gets_the_advice(tmp_path):
    a = {"steps": [{"text": "Wear gloves", "sources": [1]}], "sources": [{"title": "B", "page": 9}]}
    (tmp_path / "runs/manuals").mkdir(parents=True)
    (tmp_path / "runs/manuals/advice.json").write_text(json.dumps({"faults": {"soiling": a}}))
    pipeline.export(tmp_path / "runs", tmp_path / "models")
    p = pipeline.Pipeline(tmp_path / "models")
    assert p._finding(1, [0, 0, 1, 1], "soiling", .9, None)["manual_advice"] == a
    assert "manual_advice" not in p._finding(1, [0, 0, 1, 1], "cracking", .9, None)

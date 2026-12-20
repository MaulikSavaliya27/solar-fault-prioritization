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


def test_unsupported_steps_are_dropped():
    titles, seen = {"a": "A", "b": "B"}, []
    good, bad = {"text": "Wear gloves", "sources": [2]}, {"text": "Gloves stop cracks", "sources": [2]}
    more = {"text": "Keep the pressure below 0.5 MPa", "sources": [1]}
    replies = iter(["nonsense", json.dumps({"steps": [good, bad]}), json.dumps({"steps": [more, good]})])
    check = lambda fault, step, source: ("cracks" not in step, "not in the source")
    a = manuals.write_advice("soiling", SHOWN, titles, lambda c: seen.append(c[-1]["content"]) or next(replies), check)
    assert [x["text"] for x in a["steps"]] == [more["text"], good["text"]] and a["sources"][1] == {"title": "B", "page": 9}
    assert [x["text"] for x in a["dropped"]] == [bad["text"]] and "not in the source" in seen[2]
    always = json.dumps({"steps": [good, bad]})
    assert "failed" in manuals.write_advice("soiling", SHOWN, titles, lambda c: always, check)  # one step left is not advice


@pytest.mark.parametrize("raw, ok", [('{"supported": true, "reason": "x"}', True), ('so: {"supported": false}', False), ("", False),
                                     ('{"supported": "true"}', False), ("yes", False)])
def test_only_a_clear_yes_counts(raw, ok):
    assert manuals.read_verdict(raw)[0] is ok


def test_whole_page_is_restored():
    for n in (30, 170, 171, 300, 431, 700):
        text = " ".join(map(str, range(n)))
        items = [{"doc": "a", "page": 1, "text": t} for t in manuals.split_page(text)]
        assert manuals.whole_page(items, "a", 1)["text"] == text


def test_website_advice(tmp_path):
    p = pipeline.Pipeline(tmp_path)
    assert set(p.manual) == set(load_rules()["faults"]) - {"normal"}
    for a in p.manual.values():
        assert {n for s in a["steps"] for n in s["sources"]} == set(range(1, len(a["sources"]) + 1))
    assert p._finding(1, [0, 0, 1, 1], "soiling", .9, None)["manual_advice"] == p.manual["soiling"]
    assert "manual_advice" not in p._finding(1, [0, 0, 1, 1], "normal", .9, None)
    diode = " ".join(s["text"] for s in p.manual["substring_bypass_diode"]["steps"])
    assert "No signal there means the diode works" in diode  # the first AI version had this reversed

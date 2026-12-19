"""Stage 6: severity and priority score, plus ranking-quality measures. Rules are in configs/priority.yaml."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def load_rules(path: Path = CONFIGS / "priority.yaml") -> dict:
    rules = yaml.safe_load(Path(path).read_text())
    if abs(sum(rules["weights"].values()) - 1) > 1e-6:
        raise ValueError("priority weights must add up to 1")
    return rules


def impact(fault: str, area: float, rules: dict) -> float:
    """Severity and area combined, 0-1, without history."""
    w, f = rules["weights"], rules["faults"][fault]
    return (w["severity"] * f["severity"] + w["area"] * area) / (w["severity"] + w["area"])


def worsening(prev: tuple[str, float], now: tuple[str, float], days: float, rules: dict) -> float:
    """Growth in impact per year since the earlier inspection, 0-1. Gaps under 30 days count as 30."""
    growth = impact(*now, rules) - impact(*prev, rules)
    return float(np.clip(growth * 365 / max(days, 30), 0, 1))


def priority(fault: str, area: float | None, rules: dict, worse: float | None = None) -> dict:
    if fault not in rules["faults"]:
        raise ValueError(f"no scoring rule for fault {fault!r}")
    f, w = rules["faults"][fault], rules["weights"]
    if fault == "normal":
        return {"score": 0.0, "band": "none", "area": 0.0, "severity": 0.0, "worsening": worse, "why": f["why"]}
    area = f["area"] if area is None else area
    if area is None:
        raise ValueError(f"{fault} needs a measured area")
    area = float(np.clip(area, 0, 1))
    base = impact(fault, area, rules)
    s = base if worse is None else (1 - w["worsening"]) * base + w["worsening"] * worse
    score = round(max(100 * s, f["floor"]), 1)
    band = next(b for b, low in sorted(rules["bands"].items(), key=lambda kv: -kv[1]) if score >= low)
    return {"score": score, "band": band, "area": round(area, 4), "severity": f["severity"], "worsening": worse, "why": f["why"]}


def ndcg(relevance_in_ranked_order: list[float], k: int | None = None) -> float:
    """1.0 = the ranking puts the most important items first, judged by an expert's relevance grades."""
    rel = np.asarray(relevance_in_ranked_order, float)
    k = min(k or len(rel), len(rel))
    d = 1 / np.log2(np.arange(2, k + 2))
    ideal = (np.sort(rel)[::-1][:k] * d).sum()
    return float((rel[:k] * d).sum() / ideal) if ideal > 0 else 0.0


def spearman(a, b) -> float:
    """Rank agreement, -1 to 1, with ties given their average rank."""
    def ranks(v):
        v = np.asarray(v, float)
        _, inv, n = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(n) - (n - 1) / 2)[inv]
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")

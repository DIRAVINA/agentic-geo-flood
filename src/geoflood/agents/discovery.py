"""Data Discovery Agent: ranks registered datasets by metadata before anything is downloaded.

Suitability is 0 if a hard requirement fails (AOI outside coverage, period not covered, no open
download). Otherwise it is a weighted sum of three scores between 0 and 1.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

from ..config import registry
from ..schemas import Plan

WEIGHTS = {"resolution": 0.4, "fitness": 0.4, "freshness": 0.2}
#: Resolution (m) that is good enough for each variable; finer earns nothing extra.
TARGET_M = {"rainfall": 11000, "flood_radar": 10, "elevation": 30, "permanent_water": 30, "landcover": 10,
            "river_discharge": 1000}


def score(d: dict, plan: Plan) -> tuple[float, str]:
    """Return (suitability, reason)."""
    if d["connector"] is None:
        return 0.0, d.get("access_note", "no connector")
    c, b = d["coverage"], plan.bbox
    if not (c[0] <= b[0] and c[1] <= b[1] and c[2] >= b[2] and c[3] >= b[3]):
        return 0.0, "study area is outside the dataset coverage"
    if d["start"] and plan.start < d["start"]:
        return 0.0, f"dataset starts on {d['start']}"
    last = d["end"] or date.today() - timedelta(days=d.get("latency_days", 0))
    if d["start"] and plan.end > last:
        return 0.0, f"dataset is only complete up to about {last}"
    res = 1 / (1 + max(0.0, math.log2(d["resolution_m"] / TARGET_M[d["variable"]])))
    # cloud-blocked sensors are weak in the monsoon; proxies are second choice
    fit = 0.3 if d.get("all_weather") is False else 0.5 if d.get("proxy") else 1.0
    fresh = 1.0 if d.get("latency_days", 0) <= 3 else 0.7
    s = WEIGHTS["resolution"] * res + WEIGHTS["fitness"] * fit + WEIGHTS["freshness"] * fresh
    return round(s, 3), f"resolution {res:.2f}, fitness {fit:.2f}, freshness {fresh:.2f}"


def discover(plan: Plan) -> dict[str, list[dict]]:
    """For each variable: every known dataset with its score, best first."""
    out = {}
    for v in plan.variables:
        rows = []
        for d in registry():
            if d["variable"] == v:
                s, why = score(d, plan)
                rows.append({"id": d["id"], "title": d["title"], "repository": d["repository"], "score": s, "reason": why})
        rows.sort(key=lambda r: -r["score"])
        out[v] = rows
    return out

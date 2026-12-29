"""Central orchestrator: a LangGraph workflow that runs the agents and recovers from failures.

    plan -> discover -> retrieve <-> validate -> process -> assess -> report

`retrieve` and `validate` form a loop. A source that fails or is rejected is replaced by the
next-best dataset for the same variable, until one is accepted or none is left. Rainfall is fetched
first because its peak day decides which satellite pass to look for.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Callable, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from .agents import discovery, planner, processing, reporting, retrieval, risk, validation
from .config import OUTPUT_DIR
from .schemas import Layer, Plan


class State(TypedDict, total=False):
    query: str
    options: dict
    plan: Plan
    candidates: dict[str, list[dict]]
    tried: dict[str, list[str]]
    pending: list[Layer]
    accepted: dict[str, Layer]
    gaps: dict[str, str]
    arrays: dict[str, Any]
    facts: dict
    stats: dict
    timings: dict[str, float]
    log: list[str]
    out_dir: str
    manifest: dict


def _node(name: str, fn: Callable[[State], dict]):
    """Add timing to an agent."""
    def run(state: State) -> dict:
        t0 = time.perf_counter()
        update = fn(state)
        t = dict(state.get("timings", {}))
        t[name] = round(t.get(name, 0) + time.perf_counter() - t0, 2)
        return {**update, "timings": t}
    return run


def _log(state: State, *lines: str) -> list[str]:
    for l in lines:
        if state["options"].get("verbose"):
            print(l, flush=True)
    return state.get("log", []) + list(lines)


def plan_node(state: State) -> dict:
    o = state["options"]
    p = o.get("plan") or planner.make_plan(state["query"], o.get("planner", "auto"), o.get("model", planner.DEFAULT_MODEL))
    return {"plan": p, "log": _log(state, f"[planner] {p.place}, {p.start} to {p.end}, needs {', '.join(p.variables)} ({p.planner})")}


def discover_node(state: State) -> dict:
    c = discovery.discover(state["plan"])
    lines = []
    for v, rows in c.items():
        ok = [f"{r['id']} ({r['score']})" for r in rows if r["score"] > 0]
        lines.append(f"[discovery] {v}: " + (" > ".join(ok) or "no usable source"))
    return {"candidates": c, "tried": {v: [] for v in c}, "accepted": {}, "gaps": {}, "pending": [], "log": _log(state, *lines)}


def _next(state: State, v: str) -> str | None:
    left = [r["id"] for r in state["candidates"][v] if r["score"] > 0 and r["id"] not in state["tried"][v]]
    if state["tried"][v] and not state["options"].get("recovery", True):
        return None
    return left[0] if left else None


def _open(state: State) -> list[str]:
    return [v for v in state["candidates"] if v not in state["accepted"] and v not in state["gaps"]]


def peak_day(layer: Layer | None) -> date | None:
    """Wettest day in the accepted rainfall series."""
    if layer is None:
        return None
    s = pd.read_csv(layer.files["csv"], parse_dates=["date"]).set_index("date").rain_mm
    return s.idxmax().date() if s.notna().any() else None


def retrieve_node(state: State) -> dict:
    todo, tried, gaps, lines = _open(state), {k: list(v) for k, v in state["tried"].items()}, dict(state["gaps"]), []
    if "rainfall" in todo:
        todo = [v for v in todo if v != "flood_radar"]  # wait for the rainfall peak
    peak = peak_day(state["accepted"].get("rainfall"))
    jobs = {}
    for v in todo:
        d = _next(state, v)
        if d:
            jobs[v] = d
            tried[v].append(d)
        else:
            notes = [r["reason"] for r in state["candidates"][v] if r["score"] == 0]
            gaps[v] = "every usable source failed" if tried[v] else "; ".join(notes) or "no source is registered"
            lines.append(f"[retrieval] {v}: gap, {gaps[v]}")

    def one(item):
        v, d = item
        try:
            return v, d, retrieval.retrieve(d, state["plan"], peak, state["options"].get("faults", {}).get(d))
        except Exception as e:  # any connector problem is handled by trying the next source
            return v, d, e

    got = []
    with ThreadPoolExecutor(4) as ex:
        for v, d, r in ex.map(one, jobs.items()):
            if isinstance(r, Exception):
                lines.append(f"[retrieval] {d}: failed, {str(r)[:160]}")
            else:
                got.append(r)
                lines.append(f"[retrieval] {d}: ok" + (" (cached)" if r.extra.get("cached") else f" in {r.seconds} s"))
    return {"pending": got, "tried": tried, "gaps": gaps, "log": _log(state, *lines)}


def validate_node(state: State) -> dict:
    accepted, lines = dict(state["accepted"]), []
    for l in state["pending"]:
        if state["options"].get("validation", True):
            ok, l.checks = validation.validate(l, state["plan"])
        else:
            ok = True  # ablation
        l.status = "validated" if ok else "rejected"
        if ok:
            accepted[l.variable] = l
            lines.append(f"[validation] {l.dataset_id}: accepted")
        else:
            lines.append(f"[validation] {l.dataset_id}: rejected, " + "; ".join(f"{k}: {v}" for k, v in l.checks.items() if v != "ok"))
    return {"accepted": accepted, "pending": [], "log": _log(state, *lines)}


def after_validate(state: State) -> str:
    return "retrieve" if _open(state) else "process"


def process_node(state: State) -> dict:
    arrays, facts = processing.process(state["accepted"], state["plan"])
    return {"arrays": arrays, "facts": facts,
            "log": _log(state, f"[processing] harmonised to {facts['grid_crs']}, {facts['grid_m']} m, {facts['shape'][0]} x {facts['shape'][1]} cells")}


def assess_node(state: State) -> dict:
    arrays, stats = dict(state["arrays"]), {}
    if "water_class" in arrays:
        extra, stats = risk.assess(arrays)
        arrays |= extra
        if "rainfall" in state["accepted"]:
            s = pd.read_csv(state["accepted"]["rainfall"].files["csv"])
            stats |= {"rain_total_mm": round(float(s.rain_mm.sum()), 1), "rain_peak_mm": round(float(s.rain_mm.max()), 1),
                      "rain_peak_day": str(s.date[s.rain_mm.idxmax()])[:10]}
    msg = f"[risk] new flood water {stats['new_flood_km2']} km2" if stats else "[risk] skipped, no flood map"
    return {"arrays": arrays, "stats": stats, "log": _log(state, msg)}


def report_node(state: State) -> dict:
    if not state["options"].get("report", True):
        return {}
    p = state["plan"]
    name = state["options"].get("name") or re.sub(r"\W+", "_", f"{p.place.split(',')[0]} {p.start} {p.end}").lower()
    out = Path(state["options"].get("out", OUTPUT_DIR)) / name
    log = _log(state, f"[report] written to {out}")
    return {"manifest": reporting.write({**state, "log": log}, out), "out_dir": str(out), "log": log}


def build_graph():
    g = StateGraph(State)
    for name, fn in (("plan", plan_node), ("discover", discover_node), ("retrieve", retrieve_node), ("validate", validate_node),
                     ("process", process_node), ("assess", assess_node), ("report", report_node)):
        g.add_node(name, _node(name, fn))
    for a, b in ((START, "plan"), ("plan", "discover"), ("discover", "retrieve"), ("retrieve", "validate"),
                 ("process", "assess"), ("assess", "report"), ("report", END)):
        g.add_edge(a, b)
    g.add_conditional_edges("validate", after_validate, ["retrieve", "process"])
    return g.compile()


def run(query: str, **options) -> State:
    """Run the whole workflow. Raises planner.PlanError when the request cannot be planned."""
    return build_graph().invoke({"query": query, "options": options, "timings": {}, "log": []}, {"recursion_limit": 60})

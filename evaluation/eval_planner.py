"""Test 1: does the Planning Agent understand requests? 30 hand-written requests, 8 of which must be refused.

    python evaluation/eval_planner.py rules qwen3:4b-instruct-2507-q4_K_M
"""
import json
import sys
import time

from _common import ROOT, save

from geoflood.agents.planner import FLOOD_DEFAULT, PlanError, plan_with_llm, plan_with_rules

cases = json.loads((ROOT / "evaluation" / "queries.json").read_text(encoding="utf-8"))
for name in sys.argv[1:] or ["rules"]:
    rows, t0 = [], time.perf_counter()
    for c in cases:
        try:
            p = plan_with_rules(c["q"]) if name == "rules" else plan_with_llm(c["q"], name)
            got = {"place": p.place.split(",")[0], "start": str(p.start), "end": str(p.end),
                   "extra": [v for v in p.variables if v not in FLOOD_DEFAULT]}
        except PlanError as e:
            got = {"rejected": str(e)}
        if c.get("reject"):
            r = {"correct": "rejected" in got}
        else:
            r = {"place": got.get("place") == c["place"], "dates": (got.get("start"), got.get("end")) == (c["start"], c["end"]),
                 "variables": got.get("extra") == c["extra"]}
            r["correct"] = all(r.values())
        rows.append({"query": c["q"], "should_reject": bool(c.get("reject")), "got": got, **r})
    ok, bad = [r for r in rows if not r["should_reject"]], [r for r in rows if r["should_reject"]]
    res = {"planner": name, "seconds_per_request": round((time.perf_counter() - t0) / len(rows), 2),
           "valid_requests": len(ok), "fully_correct": sum(r["correct"] for r in ok), "place_correct": sum(r["place"] for r in ok),
           "dates_correct": sum(r["dates"] for r in ok), "variables_correct": sum(r["variables"] for r in ok),
           "should_be_refused": len(bad), "refused": sum(r["correct"] for r in bad)}
    print(res)
    for r in rows:
        if not r["correct"]:
            print("   wrong:", r["query"], "->", r["got"])
    save(f"planner_{name.replace(':', '-')}.json", {**res, "rows": rows})

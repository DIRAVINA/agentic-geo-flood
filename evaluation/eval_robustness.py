"""Test 4: fault injection. Damage the first-choice source of each variable in four ways and see what survives.

A run succeeds when all five variables are filled by undamaged data. The same faults are given to the
complete system and to versions with the validator and/or the recovery loop switched off.
"""
import time
from collections import Counter

from _common import save

from geoflood.agents.planner import plan_with_rules
from geoflood.orchestrator import run

Q = "Assess the flood in Alappuzha, Kerala in August 2018"
plan = plan_with_rules(Q)
FIRST = {"rainfall": "imerg_power", "flood_radar": "s1_grd_aws", "elevation": "cop_dem_30", "permanent_water": "jrc_gsw",
         "landcover": "worldcover_2021"}
FAULTS = ("down", "empty", "wrong_area", "bad_values")
SYSTEMS = {"complete system": {}, "no validation agent": {"validation": False}, "no recovery loop": {"recovery": False},
           "fixed script (neither)": {"validation": False, "recovery": False}}
rows = []
for system, opt in SYSTEMS.items():
    for var, src in FIRST.items():
        for f in FAULTS:
            t0 = time.perf_counter()
            try:
                s = run(Q, plan=plan, faults={src: f}, report=False, **opt)
                got = {v: l.dataset_id for v, l in s["accepted"].items()}
                damaged = got.get(var) == src
                outcome = "correct" if len(got) == 5 and not damaged else "damaged data used" if damaged else "variable missing"
                rows.append({"system": system, "variable": var, "fault": f, "outcome": outcome, "replacement": got.get(var),
                             "new_flood_km2": s["stats"].get("new_flood_km2"), "seconds": round(time.perf_counter() - t0, 1)})
            except Exception as e:
                rows.append({"system": system, "variable": var, "fault": f, "outcome": "crashed", "error": f"{type(e).__name__}: {e}"[:150]})
    print(system, dict(Counter(r["outcome"] for r in rows if r["system"] == system)), flush=True)
save("robustness.json", {"scenarios_per_system": len(FIRST) * len(FAULTS), "rows": rows,
                         "summary": {k: dict(Counter(r["outcome"] for r in rows if r["system"] == k)) for k in SYSTEMS}})

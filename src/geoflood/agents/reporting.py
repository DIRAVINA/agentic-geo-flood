"""Reporting Agent: maps, a text summary built from computed numbers, and the provenance record."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ..connectors import analysis_grid

WATER_COLORS = {0: "#eceae4", 1: "#1f4e79", 2: "#7fb2d9", 3: "#d1495b", 255: "#ffffff"}
RISK_COLORS = {0: "#ffffff", 1: "#f3e9c6", 2: "#f0a04b", 3: "#a4161a"}


def _save(path: Path, a: np.ndarray, plan) -> None:
    """Class codes are stored as they are; 0-1 indices as whole percent. 255 = no data."""
    crs, tr, h, w = analysis_grid(plan.bbox)
    if a.dtype.kind == "f":
        a = np.where(np.isfinite(a), np.round(np.nan_to_num(a) * 100), 255).astype("uint8")
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype=a.dtype, crs=crs, transform=tr,
                       nodata=255, compress="deflate", tiled=True) as d:
        d.write(a, 1)


def figure(state: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    a, plan, layers = state["arrays"], state["plan"], state["accepted"]
    crs, tr, h, w = analysis_grid(plan.bbox)
    ext = [0, w * tr.a / 1000, 0, h * tr.a / 1000]
    fig, ax = plt.subplots(2, 3, figsize=(16, 11), layout="constrained")
    ax = ax.ravel()
    for x in ax:
        x.set_xticks([]), x.set_yticks([])
    acq = layers["flood_radar"].acquired
    if "db_flood" in a:
        for x, k, d, n in ((ax[0], "db_reference", acq[1], "before"), (ax[1], "db_flood", acq[0], "flood")):
            x.imshow(a[k][::2, ::2], cmap="gray", vmin=-22, vmax=-2, extent=ext)
            x.set_title(f"Sentinel-1 VV, {n} ({d})")
    c = a["water_class"]
    ax[2].imshow(np.select([c == 1, c == 2, c == 3, c == 255], [1, 2, 3, 4], 0)[::2, ::2], extent=ext, interpolation="nearest",
                 cmap=ListedColormap([WATER_COLORS[k] for k in (0, 1, 2, 3, 255)]), vmin=0, vmax=4)
    ax[2].set_title(f"Flood map ({acq[0]})")
    ax[2].legend(handles=[Patch(color=WATER_COLORS[k], label=n) for k, n in
                          ((1, "Permanent water"), (2, "Water already there before"), (3, "New flood water"))],
                 loc="lower left", fontsize=9)
    if "elevation" in a:
        im = ax[3].imshow(a["elevation"][::2, ::2], cmap="terrain", vmin=np.percentile(a["elevation"], 1),
                          vmax=np.percentile(a["elevation"], 98), extent=ext)
        ax[3].set_title("Elevation (m)")
        fig.colorbar(im, ax=ax[3], shrink=0.7)
    if "risk_class" in a:
        ax[4].imshow(a["risk_class"][::2, ::2], cmap=ListedColormap([RISK_COLORS[k] for k in range(4)]), extent=ext,
                     norm=BoundaryNorm(np.arange(-0.5, 4), 4), interpolation="nearest")
        ax[4].set_title("Risk index class")
        ax[4].legend(handles=[Patch(color=RISK_COLORS[i], label=n) for i, n in ((1, "Low"), (2, "Medium"), (3, "High"))],
                     loc="lower left", fontsize=9)
    if "rainfall" in layers:
        s = pd.read_csv(layers["rainfall"].files["csv"], parse_dates=["date"])
        ax[5].bar(s.date, s.rain_mm, color="#2a6f97")
        ax[5].set_title("Daily rainfall over the study area (mm)")
        ax[5].set_xticks(s.date[::7]), ax[5].set_xticklabels([f"{d:%d %b}" for d in s.date[::7]])
        ax[5].set_yticks(np.arange(0, s.rain_mm.max() + 20, 20))
        ax[5].spines[["top", "right"]].set_visible(False)
        ax[5].axvline(pd.Timestamp(acq[0]), color="#d1495b", ls="--", lw=1.5)
        ax[5].text(pd.Timestamp(acq[0]), s.rain_mm.max(), " satellite pass", color="#d1495b", va="top")
    fig.suptitle(f"{plan.place}: flood assessment, {plan.start} to {plan.end}", fontsize=15)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summary(state: dict) -> str:
    plan, s = state["plan"], state.get("stats", {})
    lines = [f"# Flood assessment: {plan.place}", "", f"Request: {state['query']}",
             f"Period: {plan.start} to {plan.end}. Planner: {plan.planner}.", ""]
    if s:
        lines += [f"- New flood water: **{s['new_flood_km2']} km2** ({s['new_flood_percent_of_land']}% of the observed land)",
                  f"- Water already present in the reference image: {s['water_in_reference_km2']} km2",
                  f"- Permanent water: {s['permanent_water_km2']} km2 of a {s['study_area_km2']} km2 study area"]
        if lc := s.get("new_flood_by_landcover_km2"):
            lines.append("- New flood water by land cover: " + ", ".join(f"{k} {v} km2" for k, v in sorted(lc.items(), key=lambda x: -x[1])))
        if r := s.get("risk_class_km2"):
            lines.append(f"- Risk index: high {r['high']} km2, medium {r['medium']} km2, low {r['low']} km2")
        if "rain_total_mm" in s:
            lines.append(f"- Rainfall: {s['rain_total_mm']} mm in total, peak {s['rain_peak_mm']} mm on {s['rain_peak_day']}")
    else:
        lines.append("No flood map was produced, because no usable satellite layer was retrieved.")
    lines += ["", "## Data used", "", "| Variable | Dataset | Acquired | Source |", "|---|---|---|---|"]
    for v, l in state["accepted"].items():
        lines.append(f"| {v} | {l.title} | {', '.join(l.acquired) or 'static'} | {l.repository} |")
    if gaps := state.get("gaps"):
        lines += ["", "## Gaps", ""] + [f"- {v}: {why}" for v, why in gaps.items()]
    if plan.notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in plan.notes]
    lines += ["", "The risk index uses assumed weights and ranks places within this study area only.", ""]
    return "\n".join(lines)


def write(state: dict, out: Path) -> dict:
    """Write maps, summary.md, manifest.json and a row per layer in catalog.sqlite."""
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    if "water_class" in state.get("arrays", {}):
        for k in ("water_class", "risk", "risk_class", "susceptibility"):
            if k in state["arrays"]:
                _save(out / f"{k}.tif", state["arrays"][k], state["plan"])
                files[k] = f"{k}.tif"
        figure(state, out / "maps.png")
        files["maps"] = "maps.png"
    (out / "summary.md").write_text(summary(state), encoding="utf-8")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {"created": now, "query": state["query"], "plan": state["plan"].model_dump(mode="json"),
                "layers": [l.model_dump(mode="json", exclude={"files"}) | {"files": {k: Path(p).name for k, p in l.files.items()}}
                           for l in state["accepted"].values()],
                "discovery": state["candidates"], "gaps": state.get("gaps", {}), "processing": state.get("facts", {}),
                "statistics": state.get("stats", {}), "timings_s": state["timings"], "log": state["log"], "outputs": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    db = sqlite3.connect(out.parent / "catalog.sqlite")
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS layers (created TEXT, run TEXT, place TEXT, variable TEXT, dataset_id TEXT,
                      repository TEXT, source_ids TEXT, acquired TEXT, crs TEXT, resolution REAL, licence TEXT, status TEXT)""")
        db.executemany("INSERT INTO layers VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [
            (now, out.name, state["plan"].place, v, l.dataset_id, l.repository, ";".join(l.source_ids), ";".join(l.acquired),
             l.crs, l.resolution, l.licence, l.status) for v, l in state["accepted"].items()])
    db.close()
    return manifest


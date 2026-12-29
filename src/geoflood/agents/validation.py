"""Data Validation Agent: checks the retrieved files themselves, not what the catalogue promised."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

from ..schemas import Layer, Plan

MIN_COVERAGE = 0.7
#: Physically possible range of each file.
RANGES = {"flood": (-60, 40), "reference": (-60, 40), "water": (0, 1), "dem": (-450, 9000),
          "occurrence": (0, 100), "landcover": (10, 100), "landcover_water": (10, 100)}


def validate(layer: Layer, plan: Plan) -> tuple[bool, dict[str, str]]:
    """Return (accepted, {check: 'ok' or the problem})."""
    checks: dict[str, str] = {}
    for name, path in layer.files.items():
        checks |= {f"{name}: {k}": v for k, v in
                   (_check_series(path, plan) if path.endswith(".csv") else _check_raster(name, path, plan)).items()}
    if layer.variable == "flood_radar" and layer.acquired:
        d = date.fromisoformat(layer.acquired[0])
        ok = plan.start <= d <= plan.end + timedelta(days=12)
        checks["acquisition date"] = "ok" if ok else f"{d} is outside the requested period"
    return all(v == "ok" for v in checks.values()), checks


def _check_series(path: str, plan: Plan) -> dict[str, str]:
    s = pd.read_csv(path, parse_dates=["date"])
    s = s[(s.date >= pd.Timestamp(plan.start)) & (s.date < pd.Timestamp(plan.end) + pd.Timedelta(days=1))]
    days = (plan.end - plan.start).days + 1
    frac = s.rain_mm.notna().sum() / days
    v = s.rain_mm.dropna()
    return {"period": "ok" if frac >= 0.9 else f"only {frac:.0%} of the requested days have data",
            "values": "ok" if len(v) and v.between(0, 1500).all() else "impossible or missing rainfall values"}


def _check_raster(name: str, path: str, plan: Plan) -> dict[str, str]:
    try:
        with rasterio.open(path) as d:
            if d.crs is None:
                return {"crs": "no coordinate system"}
            l, b, r, t = transform_bounds(d.crs, "EPSG:4326", *d.bounds)
            x0, y0, x1, y1 = plan.bbox
            overlap = max(0, min(r, x1) - max(l, x0)) * max(0, min(t, y1) - max(b, y0)) / ((x1 - x0) * (y1 - y0))
            a = d.read(1, masked=True, out_shape=(min(d.height, 800), min(d.width, 800)))
    except rasterio.errors.RasterioError as e:
        return {"readable": f"cannot open file: {e}"}
    cover = overlap * a.count() / a.size
    out = {"crs": "ok", "coverage": "ok" if cover >= MIN_COVERAGE else f"covers {cover:.0%} of the study area"}
    lo, hi = RANGES[name]
    v = a.compressed()
    if name == "occurrence":
        v = v[v != 255]
    good = v.size and np.mean((v >= lo) & (v <= hi)) > 0.99
    out["values"] = "ok" if good else "impossible or missing values"
    return out

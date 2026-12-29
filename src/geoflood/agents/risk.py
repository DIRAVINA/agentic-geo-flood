"""Risk Assessment Agent: simple, transparent hazard, exposure and risk indices.

The weights are expert-style assumptions chosen for this prototype. They are not calibrated against
damage records, so the result ranks places within one study area and is not a probability.
"""

from __future__ import annotations

import numpy as np

from ..connectors import GRID_M
from .processing import EARLIER, FLOOD, NODATA, PERMANENT

SUSCEPTIBILITY_WEIGHTS = {"low elevation": 0.5, "near water": 0.3, "gentle slope": 0.2}
OBSERVED_WEIGHT = 0.6  # share of hazard that comes from water actually seen by the satellite
EXPOSURE = {50: 1.0, 40: 0.7, 95: 0.3, 10: 0.3, 20: 0.2, 30: 0.3, 90: 0.2, 60: 0.1}  # WorldCover classes
CLASS_LABEL = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare",
               90: "Herbaceous wetland", 95: "Mangrove"}
RISK_BREAKS = (0.2, 0.45)  # low | medium | high


def susceptibility(a: dict) -> np.ndarray:
    """0 to 1 terrain susceptibility; it does not use the satellite flood map."""
    land = ~a["permanent"]
    z = a["elevation"]
    base = np.percentile(z[land], 5)
    low = np.exp(-np.clip(z - base, 0, None) / 5.0)
    near = np.exp(-a["water_distance"] / 1500.0)
    flat = np.exp(-a["slope"] / 5.0)
    w = SUSCEPTIBILITY_WEIGHTS
    return (w["low elevation"] * low + w["near water"] * near + w["gentle slope"] * flat).astype("float32")


def assess(a: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Return (layers, statistics). Needs water_class; the index also needs terrain and land cover."""
    c, ha = a["water_class"], GRID_M**2 / 1e4
    land = (c != PERMANENT) & (c != NODATA)
    stats = {"study_area_km2": round(c.size * ha / 100, 1),
             "land_observed_km2": round(land.sum() * ha / 100, 1),
             "permanent_water_km2": round((c == PERMANENT).sum() * ha / 100, 1),
             "water_in_reference_km2": round((c == EARLIER).sum() * ha / 100, 1),
             "new_flood_km2": round((c == FLOOD).sum() * ha / 100, 1),
             "new_flood_percent_of_land": round(100 * (c == FLOOD).sum() / max(land.sum(), 1), 1)}
    out = {}
    if "landcover" in a:
        lc = a["landcover"]
        stats["new_flood_by_landcover_km2"] = {
            name: round(float(((lc == k) & (c == FLOOD)).sum() * ha / 100), 2) for k, name in CLASS_LABEL.items()
            if ((lc == k) & (c == FLOOD)).any()}
    if all(k in a for k in ("elevation", "permanent", "landcover")):
        s = susceptibility(a)
        observed = np.where(c == FLOOD, 1.0, np.where(c == EARLIER, 0.7, 0.0))
        hazard = OBSERVED_WEIGHT * observed + (1 - OBSERVED_WEIGHT) * s
        exposure = np.zeros(c.shape, "float32")
        for k, v in EXPOSURE.items():
            exposure[a["landcover"] == k] = v
        risk = np.where(land, hazard * exposure, np.nan).astype("float32")
        cls = np.where(land, 1 + np.digitize(np.nan_to_num(risk), RISK_BREAKS), 0).astype("uint8")
        out = {"susceptibility": np.where(land, s, np.nan).astype("float32"), "risk": risk, "risk_class": cls}
        stats["risk_class_km2"] = {n: round((cls == i + 1).sum() * ha / 100, 1) for i, n in enumerate(("low", "medium", "high"))}
    return out, stats

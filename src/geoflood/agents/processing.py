"""Geo-processing Agent: puts every layer on one grid and maps the water.

All calculations are ordinary, repeatable raster operations. No language model is involved.
"""

from __future__ import annotations

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy.ndimage import distance_transform_edt, label, median_filter

from ..connectors import GRID_M, analysis_grid, read_to_grid
from ..schemas import Layer, Plan

#: Limits for the automatic radar threshold (dB). Open water in VV is normally below about -14 dB.
THRESHOLD_LIMITS = (-20.0, -12.0)
MIN_PATCH_PX = 10       # smallest mapped patch: 10 cells of 20 m = 0.4 ha
MAX_SLOPE_DEG = 8.0     # steeper cells are treated as radar shadow, not water
PERMANENT_OCCURRENCE = 75  # % of observations 1984-2021 with water

DRY, PERMANENT, EARLIER, FLOOD, NODATA = 0, 1, 2, 3, 255
CLASS_NAMES = {DRY: "not flooded", PERMANENT: "permanent water", EARLIER: "water already present in reference image",
               FLOOD: "new flood water", NODATA: "no data"}


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold: the split that maximises variance between two classes."""
    hist, edges = np.histogram(values, bins=bins)
    mid = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * mid)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w0 / w0[-1] - m) ** 2 / (w0 * w1)
    return float(mid[np.nanargmax(between[:-1])])


def water_threshold(db: np.ndarray) -> float:
    v = db[np.isfinite(db)]
    lo, hi = np.percentile(v, [0.5, 99.5])
    return float(np.clip(otsu(v[(v >= lo) & (v <= hi)]), *THRESHOLD_LIMITS))


def remove_small(mask: np.ndarray, min_px: int = MIN_PATCH_PX) -> np.ndarray:
    lab, _ = label(mask)
    size = np.bincount(lab.ravel())
    size[0] = 0
    return size[lab] >= min_px


def radar_water(db: np.ndarray, threshold: float | None = None) -> tuple[np.ndarray, float]:
    """Water mask from calibrated VV backscatter in dB."""
    t = water_threshold(db) if threshold is None else threshold
    smooth = median_filter(np.where(np.isfinite(db), db, 0), 3)
    return remove_small((smooth < t) & np.isfinite(db)), t


def slope_degrees(dem: np.ndarray, cell: float = GRID_M) -> np.ndarray:
    gy, gx = np.gradient(dem.astype("float32"), cell)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def process(layers: dict[str, Layer], plan: Plan) -> tuple[dict[str, np.ndarray], dict]:
    """Harmonise the accepted layers to the UTM analysis grid. Returns (arrays, facts)."""
    grid = analysis_grid(plan.bbox)
    out, facts = {}, {"grid_crs": grid[0], "grid_m": GRID_M, "shape": [grid[2], grid[3]]}

    if "elevation" in layers:
        dem = read_to_grid(layers["elevation"].files["dem"], grid, Resampling.bilinear, fill=-9999).astype("float32")
        out["elevation"], out["slope"] = dem, slope_degrees(dem)
    if "landcover" in layers:
        out["landcover"] = read_to_grid(layers["landcover"].files["landcover"], grid, Resampling.mode)
    if "permanent_water" in layers:
        f = layers["permanent_water"].files
        if "occurrence" in f:
            out["permanent"] = read_to_grid(f["occurrence"], grid) >= PERMANENT_OCCURRENCE  # 255 = open sea
        else:
            out["permanent"] = read_to_grid(f["landcover_water"], grid, Resampling.mode) == 80
        near = distance_transform_edt(~remove_small(out["permanent"], 50)) * GRID_M
        out["water_distance"] = near.astype("float32")

    if "flood_radar" in layers:
        f = layers["flood_radar"].files
        if "flood" in f:  # Sentinel-1
            def load(p):
                with rasterio.open(p) as d:
                    return d.read(1, masked=True).filled(np.nan)
            db_f, db_r = load(f["flood"]), load(f["reference"])
            wet, facts["threshold_flood_db"] = radar_water(db_f)
            before, facts["threshold_reference_db"] = radar_water(db_r)
            seen = np.isfinite(db_f) & np.isfinite(db_r)
            out["db_flood"], out["db_reference"] = db_f, db_r
        else:  # Sentinel-2 alternative: no reference image, so only permanent water can be removed
            w = read_to_grid(f["water"], grid, fill=255)
            wet, before, seen = w == 1, np.zeros(w.shape, bool), w != 255
            facts["note"] = "optical source: cloud-covered cells are not mapped and there is no reference image"
        if "slope" in out:
            steep = out["slope"] > MAX_SLOPE_DEG
            wet, before = wet & ~steep, before & ~steep
        perm = out.get("permanent", np.zeros(wet.shape, bool))
        c = np.full(wet.shape, DRY, "uint8")
        c[wet & before] = EARLIER
        c[wet & ~before] = FLOOD
        c[perm] = PERMANENT
        c[~seen & ~perm] = NODATA
        out["water_class"] = c
        out["wet"] = wet
    return out, facts

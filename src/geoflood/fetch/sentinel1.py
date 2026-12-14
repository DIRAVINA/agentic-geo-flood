"""Sentinel-1 GRD from Microsoft Planetary Computer (free, no account needed).

The GRD assets are Cloud-Optimised GeoTIFFs in radar geometry with ground
control points (GCPs), not a map grid. We warp only the AOI onto a regular
EPSG:4326 grid with GDAL, so only the needed blocks are downloaded.

Values are raw digital numbers (DN), not calibrated sigma0. Calibration to dB
and speckle filtering are step 3 (deterministic tools).
"""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path

import numpy as np
import planetary_computer
import pystac
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import box, shape

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-1-grd"
LICENCE = "Copernicus Sentinel data terms (free, full and open)"

# ~10 m at the equator. Kept in degrees so all step-1 layers share EPSG:4326.
DEFAULT_RES_DEG = 0.0001


def search(bbox, window: tuple[date, date]) -> list[pystac.Item]:
    """All IW-mode GRD scenes with VV intersecting the bbox in the date window."""
    client = Client.open(PC_STAC, modifier=planetary_computer.sign_inplace)
    s = client.search(
        collections=[COLLECTION],
        bbox=list(bbox),
        datetime=f"{window[0].isoformat()}/{window[1].isoformat()}",
        query={"sar:instrument_mode": {"eq": "IW"}},
        max_items=200,
    )
    items = [it for it in s.items() if "vv" in it.assets]
    return sorted(items, key=lambda it: it.datetime)


def aoi_coverage(item: pystac.Item, bbox) -> float:
    """Fraction of the AOI covered by the scene footprint (0 to 1)."""
    aoi = box(*bbox)
    return shape(item.geometry).intersection(aoi).area / aoi.area


def _orbit_key(item: pystac.Item) -> tuple:
    p = item.properties
    return (p.get("sat:relative_orbit"), p.get("sat:orbit_state"))


def pick_pair(
    bbox, pre_window, flood_window, flood_peak: date, min_coverage: float = 0.95
) -> tuple[pystac.Item, pystac.Item]:
    """Choose (pre, flood) scenes from the same relative orbit and direction.

    Flood scene: covers the AOI and is closest to the flood peak.
    Pre scene: covers the AOI, same orbit geometry, latest before the flood window.
    """
    flood_items = [it for it in search(bbox, flood_window) if aoi_coverage(it, bbox) >= min_coverage]
    if not flood_items:
        raise RuntimeError(f"No Sentinel-1 scene covers the AOI in flood window {flood_window}")
    peak = datetime.combine(flood_peak, datetime.min.time())
    flood_items.sort(key=lambda it: abs(it.datetime.replace(tzinfo=None) - peak))

    pre_items = [it for it in search(bbox, pre_window) if aoi_coverage(it, bbox) >= min_coverage]
    for flood_item in flood_items:
        same_geom = [it for it in pre_items if _orbit_key(it) == _orbit_key(flood_item)]
        if same_geom:
            return same_geom[-1], flood_item
    raise RuntimeError(
        "Found flood scenes but no pre-flood scene with the same relative orbit and direction. "
        "Widen pre_window in the event config."
    )


def clip_asset(
    item: pystac.Item, asset_key: str, bbox, out_path: Path, res_deg: float = DEFAULT_RES_DEG
) -> Path:
    """Warp one GRD polarisation (e.g. 'vv') onto an EPSG:4326 grid over the bbox."""
    href = item.assets[asset_key].href
    min_lon, min_lat, max_lon, max_lat = bbox
    width = math.ceil((max_lon - min_lon) / res_deg)
    height = math.ceil((max_lat - min_lat) / res_deg)
    dst_transform = from_origin(min_lon, max_lat, res_deg, res_deg)  # exact res, top-left anchored

    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2")
    with rasterio.Env(**env), rasterio.open(href) as src:
        gcps, gcp_crs = src.gcps
        vrt_kw = dict(
            crs="EPSG:4326",
            transform=dst_transform,
            width=width,
            height=height,
            resampling=Resampling.bilinear,
            src_nodata=0,
            nodata=0,
        )
        if gcps:  # GRD in radar geometry: georeference through its GCPs
            vrt_kw["src_crs"] = gcp_crs
        with WarpedVRT(src, **vrt_kw) as vrt:
            data = vrt.read(1)

    if not np.any(data):
        raise RuntimeError(f"{item.id}/{asset_key}: AOI window is empty (all NoData)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(
        driver="GTiff", dtype=data.dtype, count=1, width=width, height=height,
        crs="EPSG:4326", transform=dst_transform, nodata=0,
        compress="deflate", tiled=True, blockxsize=512, blockysize=512,
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(stac_item=item.id, asset=asset_key, datetime=item.datetime.isoformat(),
                        units="DN (uncalibrated)")
    return out_path

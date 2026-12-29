"""Repository connectors. Each one downloads a single dataset for an AOI and period.

All sources are open and need no account. Only the AOI is read from each cloud-optimised file.
A connector returns (files, source_ids, acquired, extra); it raises on failure, and the
orchestrator decides what to do next.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.vrt
import rasterio.warp
import requests
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt, map_coordinates, uniform_filter
from shapely.geometry import box, shape
from shapely.ops import unary_union

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "1")

GRID_M = 20  # analysis grid, metres
S1 = "https://sentinel-s1-l1c.s3.amazonaws.com/"
S2 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"


class NoData(RuntimeError):
    """The repository answered, but has nothing suitable for this request."""


def _get(url: str, **params) -> requests.Response:
    r = requests.get(url, params=params or None, timeout=60)
    r.raise_for_status()
    return r


def analysis_grid(bbox):
    """UTM grid covering the bbox: (crs, transform, height, width)."""
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    crs = f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"
    l, b, r, t = rasterio.warp.transform_bounds("EPSG:4326", crs, *bbox)
    l, t = math.floor(l / GRID_M) * GRID_M, math.ceil(t / GRID_M) * GRID_M
    return crs, from_origin(l, t, GRID_M, GRID_M), math.ceil((t - b) / GRID_M), math.ceil((r - l) / GRID_M)


def _write(path: Path, a: np.ndarray, crs, transform, nodata) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype,
                       crs=crs, transform=transform, nodata=nodata, compress="deflate", tiled=True) as d:
        d.write(a, 1)
    return str(path)


# --------------------------------------------------------------------------- rainfall
def _rain_csv(series: pd.Series, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    p = out / "rainfall_daily.csv"
    series.rename("rain_mm").rename_axis("date").to_csv(p)
    return {"csv": str(p)}


def _rain_power(url: str, var: str, bbox, start: date, end: date, out: Path):
    import xarray as xr

    ds = xr.open_zarr(url, consolidated=True)[var]
    # nearest cells to a small set of points inside the AOI, so coarse grids still return data
    lats, lons = np.linspace(bbox[1], bbox[3], 5), np.linspace(bbox[0], bbox[2], 5)
    s = ds.sel(time=slice(str(start), str(end))).sel(lat=lats, lon=lons, method="nearest").mean(("lat", "lon"))
    return _rain_csv(s.to_series(), out), [f"{url}#{var}"], [str(start), str(end)], {"units": ds.attrs.get("units", "")}


def rain_power_imerg(bbox, start, end, out, **_):
    return _rain_power("https://nasa-power.s3.us-west-2.amazonaws.com/imerg/temporal/power_imerg_daily_temporal_utc.zarr",
                       "IMERG_PRECTOT", bbox, start, end, out)


def rain_power_merra2(bbox, start, end, out, **_):
    return _rain_power("https://nasa-power.s3.us-west-2.amazonaws.com/merra2/temporal/power_merra2_daily_temporal_utc.zarr",
                       "PRECTOTCORR", bbox, start, end, out)


def rain_persiann(bbox, start, end, out, **_):
    import io

    import xarray as xr

    warnings.filterwarnings("ignore", message=".*multiple fill values.*")
    base = "https://noaa-cdr-precip-persiann-pds.s3.amazonaws.com/"
    keys = {}
    for y in range(start.year, end.year + 1):
        xml = _get(base, **{"list-type": 2, "prefix": f"data/{y}/"}).text
        keys.update({m[1]: m[0] for m in re.findall(r"<Key>([^<]*_(\d{8})_c\d+\.nc)</Key>", xml)})
    days = [d.date() for d in pd.date_range(start, end)]
    if missing := [d for d in days if f"{d:%Y%m%d}" not in keys]:
        raise NoData(f"PERSIANN-CDR has no file for {missing[0]}")

    def one(d):
        ds = xr.open_dataset(io.BytesIO(_get(base + keys[f"{d:%Y%m%d}"]).content), engine="h5netcdf")
        p = ds.precipitation.sel(lat=np.linspace(bbox[1], bbox[3], 5), lon=np.linspace(bbox[0], bbox[2], 5) % 360,
                                 method="nearest")
        return float(p.mean())

    with ThreadPoolExecutor(8) as ex:
        s = pd.Series(list(ex.map(one, days)), index=pd.to_datetime(days))
    return _rain_csv(s, out), [keys[f"{d:%Y%m%d}"] for d in days], [str(start), str(end)], {"units": "mm/day"}


# --------------------------------------------------------------------------- Sentinel-1
def _s1_relative_orbit(name: str) -> int:
    absolute = int(name.split("_")[6])
    return (absolute - {"S1A": 73, "S1B": 27, "S1C": 172}.get(name[:3], 73)) % 175 + 1


def s1_scenes(bbox, day: date) -> list[dict]:
    """Sentinel-1 scenes over the AOI on one UTC day, from the public bucket listing."""
    names, token = [], None
    prefix = f"GRD/{day.year}/{day.month}/{day.day}/IW/DV/"
    while True:
        q = {"list-type": 2, "prefix": prefix, "delimiter": "/", **({"continuation-token": token} if token else {})}
        xml = _get(S1, **q).text
        names += re.findall(r"<Prefix>[^<]*/(S1[^/<]*)/</Prefix>", xml)
        m = re.search(r"<NextContinuationToken>([^<]*)", xml)
        if not m:
            break
        token = m[1]
    # Sentinel-1 passes at about 06:00 and 18:00 local solar time: skip other hours of the day
    lon = (bbox[0] + bbox[2]) / 2

    def near(n):
        h = (int(n.split("_")[4][9:11]) + int(n.split("_")[4][11:13]) / 60 + lon / 15) % 24
        return min(abs(h - 6), abs(h - 18)) < 1.0

    aoi = box(*bbox)

    def info(n):
        fp = shape(_get(f"{S1}{prefix}{n}/productInfo.json").json()["footprint"])
        return {"name": n, "path": prefix + n, "footprint": fp} if fp.intersects(aoi) else None

    with ThreadPoolExecutor(24) as ex:
        found = [s for s in ex.map(info, [n for n in names if near(n)]) if s]
    # a scene can be published twice: keep one per start time
    return list({s["name"][:32]: s for s in found}.values())


def s1_passes(bbox, day: date) -> list[dict]:
    """Group scenes into passes and measure how much of the AOI each pass covers."""
    aoi, groups = box(*bbox), {}
    for s in s1_scenes(bbox, day):
        groups.setdefault(s["name"].split("_")[6], []).append(s)
    return sorted(({"day": day, "orbit": _s1_relative_orbit(g[0]["name"]), "platform": g[0]["name"][:3],
                    "time": g[0]["name"].split("_")[4], "scenes": sorted(g, key=lambda s: s["name"]),
                    "coverage": unary_union([s["footprint"] for s in g]).intersection(aoi).area / aoi.area}
                   for g in groups.values()), key=lambda p: -p["coverage"])


def _geolocate(points: list[dict], lon, lat, height):
    """Image (row, col) of each target, by inverting the geolocation grid of the product.

    Each grid point gives lon/lat for one line, pixel and *reference height*. Ground lower than that
    height appears farther along the range axis by dh / tan(incidence angle), several hundred metres
    in coastal scenes that also contain hills, so the target height has to be used.
    Returns ((row, col), residual in pixels).
    """
    P = {k: np.array([p[k] for p in points]) for k in points[0]}
    order = np.lexsort((P["pixel"], P["line"]))
    rows, cols = np.unique(P["line"]), np.unique(P["pixel"])

    def spline(k):
        return RectBivariateSpline(rows, cols, P[k][order].reshape(len(rows), len(cols)), kx=min(3, len(rows) - 1), ky=3)

    fx, fy, fz, fi = (spline(k) for k in ("longitude", "latitude", "height", "incidenceAngle"))
    x0, y0 = P["longitude"].mean(), P["latitude"].mean()

    def basis(u, v):
        u, v = np.ravel(u) - x0, np.ravel(v) - y0
        return np.stack([u**i * v**j for i in range(4) for j in range(4 - i)], 1)

    # cubic polynomial as a first guess, then corrections against the bicubic spline of the grid
    coef, *_ = np.linalg.lstsq(basis(P["longitude"], P["latitude"]), np.stack([P["line"], P["pixel"]], 1), rcond=None)
    target = basis(lon, lat) @ coef
    est = target.copy()
    inside = (est[:, 0] > 0) & (est[:, 0] < rows[-1]) & (est[:, 1] > 0) & (est[:, 1] < cols[-1])
    step = np.zeros_like(est)
    for _ in range(6):
        step = target - basis(fx(est[:, 0], est[:, 1], grid=False), fy(est[:, 0], est[:, 1], grid=False)) @ coef
        step[~inside] = 0  # no grid points outside the scene
        est += step
    r, c = np.clip(est[:, 0], 0, rows[-1]), np.clip(est[:, 1], 0, cols[-1])
    dh = fz(r, c, grid=False) - np.ravel(height)
    est[:, 1] += dh / np.tan(np.radians(fi(r, c, grid=False))) / 10.0  # 10 m pixels
    return est.T.reshape(2, *np.shape(lon)), float(np.abs(step).max())


def _s1_sigma0(scene: dict, grid, height) -> np.ndarray:
    """Calibrated sigma0 (linear) of one scene on the analysis grid; NaN outside the scene."""
    crs, tr, h, w = grid
    base = f"{S1}{scene['path']}/"
    cal = ET.fromstring(_get(base + "annotation/calibration/calibration-iw-vv.xml").content)
    vec = cal.findall(".//calibrationVector")
    lines = np.array([int(v.find("line").text) for v in vec])
    pixels = np.array(vec[0].find("pixel").text.split(), float)
    lut = np.array([np.interp(pixels, np.array(v.find("pixel").text.split(), float),
                              np.array(v.find("sigmaNought").text.split(), float)) for v in vec])

    # lon/lat of every 10th grid cell, then upsample: the geometry is smooth
    rows, cols = np.arange(0, h + 10, 10), np.arange(0, w + 10, 10)
    xs, ys = tr.c + (cols + 0.5) * tr.a, tr.f + (rows + 0.5) * tr.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(*np.meshgrid(xs, ys))

    ann = ET.fromstring(_get(base + "annotation/iw-vv.xml").content)
    points = [{k: float(p.find(k).text) for k in ("line", "pixel", "latitude", "longitude", "height", "incidenceAngle")}
              for p in ann.iter("geolocationGridPoint")]
    coarse, err = _geolocate(points, lon, lat, height)
    with rasterio.open("/vsicurl/" + base + "measurement/iw-vv.tiff") as d:
        r0, r1 = int(max(coarse[0].min() - 20, 0)), int(min(coarse[0].max() + 20, d.height))
        c0, c1 = int(max(coarse[1].min() - 20, 0)), int(min(coarse[1].max() + 20, d.width))
        if r1 - r0 < 50 or c1 - c0 < 50:
            return np.full((h, w), np.nan, "float32"), 0.0
        dn = d.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype("float32")

    rr, cc = np.mgrid[0:h, 0:w]
    up = [rr / 10.0, cc / 10.0]
    row = map_coordinates(coarse[0], up, order=1)
    col = map_coordinates(coarse[1], up, order=1)
    # 5 x 5 mean of intensity = multilooking, which suppresses speckle before resampling to 20 m
    valid = (dn > 0).astype("float32")
    power = uniform_filter(dn**2, 5) / np.maximum(uniform_filter(valid, 5), 1e-3)
    pos = [row - r0, col - c0]
    out = map_coordinates(power, pos, order=1, cval=np.nan)
    ok = map_coordinates(valid, pos, order=0, cval=0) > 0
    a = map_coordinates(lut, [np.interp(row, lines, np.arange(len(lines))), np.interp(col, pixels, np.arange(len(pixels)))],
                        order=1, mode="nearest")
    return np.where(ok, out / a**2, np.nan).astype("float32"), err


def _coarse_height(bbox, grid, geoid_m: float) -> np.ndarray:
    """Ellipsoidal ground height at every 10th grid cell (200 m), from Copernicus GLO-90."""
    crs, tr, h, w = grid
    coarse = (crs, tr * rasterio.Affine.scale(10), len(range(0, h + 10, 10)), len(range(0, w + 10, 10)))
    with tempfile.TemporaryDirectory() as tmp:
        path = _dem(90)(bbox, None, None, Path(tmp))[0]["dem"]
        z = read_to_grid(path, coarse, Resampling.average, fill=-9999).astype("float32")
    return np.where(z < -500, 0, z) + geoid_m


def _s1_mosaic(p: dict, grid, height, path: Path):
    parts = [_s1_sigma0(s, grid, height) for s in p["scenes"]]
    stack = np.stack([a for a, _ in parts])
    n = np.isfinite(stack).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10 * np.log10(np.where(n > 0, np.nansum(stack, axis=0) / np.maximum(n, 1), np.nan))
    # neighbouring scenes meet without overlap: close the one- or two-cell seam between them
    dist, (ri, ci) = distance_transform_edt(~np.isfinite(db), return_indices=True)
    db = np.where(dist <= 2.5, db[ri, ci], db)
    db[~np.isfinite(db)] = -9999
    return _write(path, db.astype("float32"), grid[0], grid[1], -9999), max(r for _, r in parts)


def s1_grd(bbox, start, end, out, peak: date | None = None, geoid_m: float = 0.0, **_):
    """First full-coverage pass on or after the rainfall peak, plus a same-orbit reference pass."""
    peak = peak or start + (end - start) / 2
    flood = None
    for i in range(13):
        day = peak + timedelta(days=i)
        if day > date.today():
            break
        cand = [p for p in s1_passes(bbox, day) if p["coverage"] >= 0.9]
        if cand:
            flood = cand[0]
            break
    if flood is None:
        raise NoData(f"no Sentinel-1 pass covers 90% of the AOI within 12 days after {peak}")
    ref = None
    for back in (48, 60, 36, 72, 24):
        cand = [p for p in s1_passes(bbox, flood["day"] - timedelta(days=back))
                if p["orbit"] == flood["orbit"] and p["coverage"] >= 0.9]
        if cand:
            ref = cand[0]
            break
    if ref is None:
        raise NoData("no earlier Sentinel-1 pass with the same orbit was found")
    grid = analysis_grid(bbox)
    height = _coarse_height(bbox, grid, geoid_m)
    with ThreadPoolExecutor(2) as ex:
        f = ex.submit(_s1_mosaic, flood, grid, height, out / "s1_vv_flood_db.tif")
        r = ex.submit(_s1_mosaic, ref, grid, height, out / "s1_vv_reference_db.tif")
        (fp, rms1), (rp, rms2) = f.result(), r.result()
    return ({"flood": fp, "reference": rp}, [s["name"] for p in (flood, ref) for s in p["scenes"]],
            [str(flood["day"]), str(ref["day"])],
            {"relative_orbit": flood["orbit"], "peak_used": str(peak), "geolocation_residual_px": round(max(rms1, rms2), 3),
             "sensor": "sar"})


# --------------------------------------------------------------------------- Sentinel-2
def s2_scenes(bbox, d0: date, d1: date) -> list[dict]:
    import mgrs

    t = mgrs.MGRS().toMGRS((bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2, MGRSPrecision=0)
    if isinstance(t, bytes):
        t = t.decode()
    zone, band, sq = t[:-3], t[-3], t[-2:]
    found, months = [], sorted({(d.year, d.month) for d in pd.date_range(d0, d1)})
    for y, m in months:
        prefix = f"sentinel-s2-l2a-cogs/{int(zone)}/{band}/{sq}/{y}/{m}/"
        xml = _get(S2, **{"list-type": 2, "prefix": prefix, "delimiter": "/"}).text
        for n in re.findall(r"<Prefix>[^<]*/(S2[^/<]*)/</Prefix>", xml):
            day = date.fromisoformat(f"{n.split('_')[2][:4]}-{n.split('_')[2][4:6]}-{n.split('_')[2][6:]}")
            if d0 <= day <= d1:
                p = _get(f"{S2}{prefix}{n}/{n}.json").json()["properties"]
                found.append({"name": n, "day": day, "url": f"{S2}{prefix}{n}/", "cloud": p.get("eo:cloud_cover", 100)})
    return sorted(found, key=lambda s: s["cloud"])


def read_to_grid(url: str, grid, resampling=Resampling.nearest, bands=1, fill=0) -> np.ndarray:
    crs, tr, h, w = grid
    with rasterio.open(url) as d, rasterio.vrt.WarpedVRT(d, crs=crs, transform=tr, height=h, width=w,
                                                         resampling=resampling, nodata=d.nodata or fill) as v:
        return v.read(bands)


def s2_water(bbox, start, end, out, peak: date | None = None, max_cloud=60, **_):
    """Optical water mask (MNDWI > 0) on cloud-free pixels: 1 water, 0 land, 255 cloud or no data."""
    centre = peak or start + (end - start) / 2
    scenes = [s for s in s2_scenes(bbox, centre, min(centre + timedelta(days=10), date.today())) if s["cloud"] <= max_cloud]
    if not scenes:
        raise NoData(f"every Sentinel-2 scene near {centre} is more than {max_cloud}% cloudy")
    grid, s = analysis_grid(bbox), scenes[0]
    with ThreadPoolExecutor(3) as ex:
        g, sw, scl = ex.map(lambda b: read_to_grid(f"/vsicurl/{s['url']}{b}.tif", grid), ("B03", "B11", "SCL"))
    g, sw = g.astype("float32"), sw.astype("float32")
    bad = np.isin(scl, [0, 1, 3, 8, 9, 10]) | (g + sw == 0)
    m = np.where(bad, 255, (g - sw) / np.maximum(g + sw, 1) > 0).astype("uint8")
    return ({"water": _write(out / "s2_water.tif", m, grid[0], grid[1], 255)}, [s["name"]], [str(s["day"])],
            {"scene_cloud_percent": round(s["cloud"], 1), "clear_fraction": round(float((m != 255).mean()), 3), "sensor": "optical"})


# --------------------------------------------------------------------------- static rasters
def _clip_tiles(urls: list[str], bbox, path: Path, resampling=Resampling.nearest):
    """Read the AOI from one or more EPSG:4326 tiles and write one GeoTIFF in the source CRS."""
    src = [rasterio.open("/vsicurl/" + u) for u in urls]
    bbox = _pad(bbox)
    try:
        a, tr = merge(src, bounds=bbox, resampling=resampling)
        return _write(path, a[0], src[0].crs, tr, src[0].nodata)
    finally:
        for s in src:
            s.close()


def _pad(bbox, d=0.005):
    """Slightly larger box, so the corners of the UTM grid are filled too."""
    return bbox[0] - d, bbox[1] - d, bbox[2] + d, bbox[3] + d


def _tiles(bbox, step):
    bbox = _pad(bbox)
    return [(la, lo) for la in range(math.floor(bbox[1] / step) * step, math.ceil(bbox[3] / step) * step, step)
            for lo in range(math.floor(bbox[0] / step) * step, math.ceil(bbox[2] / step) * step, step)]


def _ll(la, lo, sep=""):
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{sep}{'E' if lo >= 0 else 'W'}{abs(lo):03d}{sep}"


def _dem(res):
    sec, bucket = ("10", "30m") if res == 30 else ("30", "90m")

    def fetch(bbox, start, end, out, **_):
        names = [f"Copernicus_DSM_COG_{sec}_{_ll(a, o, '_00_')}DEM" for a, o in _tiles(bbox, 1)]
        urls = [f"https://copernicus-dem-{bucket}.s3.amazonaws.com/{n}/{n}.tif" for n in names]
        return {"dem": _clip_tiles(urls, bbox, out / "dem.tif")}, names, [], {}
    return fetch


def _worldcover(year, version, name="landcover"):
    def fetch(bbox, start, end, out, **_):
        names = [f"ESA_WorldCover_10m_{year}_{version}_{_ll(a, o)}_Map" for a, o in _tiles(bbox, 3)]
        urls = [f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/{version}/{year}/map/{n}.tif" for n in names]
        return {name: _clip_tiles(urls, bbox, out / f"{name}.tif")}, names, [], {}
    return fetch


def jrc_gsw(bbox, start, end, out, **_):
    def name(la, lo):  # tiles are named by their top-left corner
        t = la + 10
        return f"occurrence_{abs(lo)}{'E' if lo >= 0 else 'W'}_{abs(t)}{'N' if t >= 0 else 'S'}v1_4_2021"
    names = [name(a, o) for a, o in _tiles(bbox, 10)]
    urls = [f"https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/{n}.tif" for n in names]
    return {"occurrence": _clip_tiles(urls, bbox, out / "water_occurrence.tif")}, names, [], {}


CONNECTORS = {
    "rain_power_imerg": rain_power_imerg, "rain_power_merra2": rain_power_merra2, "rain_persiann": rain_persiann,
    "s1_grd": s1_grd, "s2_water": s2_water, "cop_dem_30": _dem(30), "cop_dem_90": _dem(90), "jrc_gsw": jrc_gsw,
    "worldcover_2021": _worldcover(2021, "v200"), "worldcover_2020": _worldcover(2020, "v100"),
    "worldcover_water": _worldcover(2021, "v200", "landcover_water"),
}

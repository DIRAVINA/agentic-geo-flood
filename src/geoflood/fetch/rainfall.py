"""Daily rainfall for the AOI.

Primary: IMD 0.25 deg gridded rainfall via imdlib (free, no account).
Fallback: CHIRPS v2.0 0.05 deg daily via NOAA ERDDAP (free, no account).

Both are coarse compared with the AOI, so we keep every grid cell that touches
the bbox (padded by one cell) and also save the AOI-mean daily series.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import xarray as xr

IMD_RES = 0.25
IMD_LICENCE = "IMD gridded rainfall (Pai et al. 2014), free for research use; cite IMD"
CHIRPS_ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/chirps20GlobalDailyP05.nc"
CHIRPS_LICENCE = "CHIRPS v2.0 (Funk et al. 2015), public domain / CC0"


def _pad(bbox, pad):
    min_lon, min_lat, max_lon, max_lat = bbox
    return min_lon - pad, min_lat - pad, max_lon + pad, max_lat + pad


def imd_rainfall(bbox, window: tuple[date, date], cache_dir: Path) -> xr.DataArray:
    """Download IMD yearly rainfall file(s) with imdlib and subset to bbox and dates."""
    import imdlib

    cache_dir.mkdir(parents=True, exist_ok=True)
    y0, y1 = window[0].year, window[1].year
    # get_data downloads into file_dir/rain/<year>.grd; skip download if present.
    have = all((cache_dir / "rain" / f"{y}.grd").exists() for y in range(y0, y1 + 1))
    if not have:
        imdlib.get_data("rain", y0, y1, fn_format="yearwise", file_dir=str(cache_dir))
    ds = imdlib.open_data("rain", y0, y1, fn_format="yearwise", file_dir=str(cache_dir)).get_xarray()
    da = ds["rain"]
    da = da.where(da >= 0)  # IMD uses -999 for missing / sea
    min_lon, min_lat, max_lon, max_lat = _pad(bbox, IMD_RES)
    da = da.sel(lat=slice(min_lat, max_lat), lon=slice(min_lon, max_lon))
    da = da.sel(time=slice(str(window[0]), str(window[1])))
    if da.size == 0 or da.isnull().all():
        raise RuntimeError("IMD subset is empty for this AOI and period")
    da.attrs.update(units="mm/day", source="IMD 0.25 deg gridded rainfall via imdlib")
    return da


def chirps_rainfall(bbox, window: tuple[date, date]) -> xr.DataArray:
    """Fallback: subset CHIRPS daily on NOAA ERDDAP (server-side subsetting)."""
    import tempfile
    import urllib.request

    min_lon, min_lat, max_lon, max_lat = _pad(bbox, 0.05)
    query = (
        f"precip[({window[0]}T00:00:00Z):1:({window[1]}T00:00:00Z)]"
        f"[({min_lat}):1:({max_lat})][({min_lon}):1:({max_lon})]"
    )
    url = f"{CHIRPS_ERDDAP}?{urllib.request.quote(query, safe='():,[]')}"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "chirps.nc"
        urllib.request.urlretrieve(url, path)
        with xr.open_dataset(path) as ds:
            da = ds["precip"].load()
    da = da.rename({"latitude": "lat", "longitude": "lon"})
    da.attrs.update(units="mm/day", source="CHIRPS v2.0 daily 0.05 deg via NOAA ERDDAP")
    return da


def aoi_mean_series(da: xr.DataArray) -> pd.Series:
    s = da.mean(dim=("lat", "lon"), skipna=True).to_series()
    s.index = pd.to_datetime(s.index).date
    s.name = "rain_mm_aoi_mean"
    return s

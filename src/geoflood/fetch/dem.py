"""Copernicus DEM GLO-30 from the AWS Open Data bucket (free, no account).

Tiles are 1 x 1 degree COGs named by their south-west corner, e.g.
Copernicus_DSM_COG_10_N09_00_E076_00_DEM. Tiles over open sea do not exist.
"""

from __future__ import annotations

import math
from pathlib import Path

import rasterio
from rasterio.merge import merge

BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"
LICENCE = "Copernicus DEM GLO-30 © DLR e.V. 2010-2014 and © Airbus 2014-2018, provided under COPERNICUS by the EU and ESA"


def tile_name(lat: int, lon: int) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"


def tile_names(bbox) -> list[str]:
    min_lon, min_lat, max_lon, max_lat = bbox
    lats = range(math.floor(min_lat), math.ceil(max_lat))
    lons = range(math.floor(min_lon), math.ceil(max_lon))
    return [tile_name(la, lo) for la in lats for lo in lons]


def tile_url(name: str) -> str:
    return f"{BASE_URL}/{name}/{name}.tif"


def fetch_dem(bbox, out_path: Path) -> tuple[Path, list[str]]:
    """Mosaic and clip the GLO-30 tiles covering bbox. Returns (path, tiles used)."""
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES")
    used, sources = [], []
    with rasterio.Env(**env):
        for name in tile_names(bbox):
            try:
                sources.append(rasterio.open(tile_url(name)))
                used.append(name)
            except rasterio.errors.RasterioIOError:
                pass  # no tile here (sea)
        if not sources:
            raise RuntimeError(f"No Copernicus DEM tiles found for bbox {bbox}")
        try:
            mosaic, transform = merge(sources, bounds=tuple(bbox))
            profile = sources[0].profile.copy()
        finally:
            for s in sources:
                s.close()

    profile.update(
        driver="GTiff", height=mosaic.shape[1], width=mosaic.shape[2], transform=transform,
        compress="deflate", tiled=True, blockxsize=256, blockysize=256,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mosaic)
        dst.update_tags(tiles=",".join(used), units="metres (EGM2008)")
    return out_path, used

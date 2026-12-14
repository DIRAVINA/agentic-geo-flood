"""Provenance records: what was fetched, from where, when, and in which CRS.

This is the seed of the dataset registry (plan, week 4). For now records go to
a JSON manifest next to the data; later they move into PostGIS.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import rasterio


@dataclass
class LayerRecord:
    layer: str  # e.g. "s1_vv_pre", "dem", "rain_daily"
    source: str  # e.g. "Microsoft Planetary Computer: sentinel-1-grd"
    path: str
    acquired: str | None = None  # acquisition date/time or period
    source_id: str | None = None  # STAC item id, tile name, file name
    licence: str | None = None
    crs: str | None = None
    resolution: tuple[float, float] | None = None
    shape: tuple[int, ...] | None = None
    bounds: tuple[float, float, float, float] | None = None
    seconds: float | None = None  # time taken to fetch (Baseline 1 timing)
    notes: str = ""
    fetched_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @classmethod
    def from_raster(cls, path: Path, **kw) -> "LayerRecord":
        with rasterio.open(path) as ds:
            return cls(
                path=str(path),
                crs=ds.crs.to_string() if ds.crs else None,
                resolution=tuple(abs(r) for r in ds.res),
                shape=(ds.count, ds.height, ds.width),
                bounds=tuple(ds.bounds),
                **kw,
            )


def write_manifest(records: list[LayerRecord], out_path: Path, extra: dict | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**(extra or {}), "layers": [asdict(r) for r in records]}
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

"""Step 1 / Baseline 1: fetch the raw layers for one past flood event, by hand.

Fetches, for the event's AOI:
  1. Sentinel-1 GRD VV + VH, one scene before and one during the flood
     (Microsoft Planetary Computer, no account)
  2. Copernicus DEM GLO-30 (AWS Open Data, no account)
  3. Daily rainfall: IMD gridded via imdlib, falling back to CHIRPS

Every step is timed. Results go to data/<event_id>/:
  manifest.json   provenance for each layer (source, id, date, CRS, resolution, seconds)
  timing.csv      seconds per step  -> this is "Baseline 1" in the evaluation
  quicklook.png   a picture to check the layers by eye

Usage:
  python scripts/01_fetch_event_data.py                    # default: kerala_2018
  python scripts/01_fetch_event_data.py --event kerala_2018
  python scripts/01_fetch_event_data.py --event configs/events/my_event.yaml --skip rain
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from geoflood.config import load_event
from geoflood.fetch import dem, rainfall, sentinel1
from geoflood.provenance import LayerRecord, write_manifest

STEPS = ("s1", "dem", "rain")


@contextmanager
def timer(name: str, timings: dict):
    print(f"\n==> {name} ...", flush=True)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round(time.perf_counter() - t0, 1)
        print(f"    {name}: {timings[name]} s", flush=True)


def fetch_s1(cfg, out: Path, timings: dict) -> list[LayerRecord]:
    records = []
    with timer("s1_search", timings):
        pre, flood = sentinel1.pick_pair(cfg.bbox, cfg.pre_window, cfg.flood_window, cfg.flood_peak)
        orbit = flood.properties.get("sat:relative_orbit"), flood.properties.get("sat:orbit_state")
        print(f"    pre:   {pre.id}\n    flood: {flood.id}\n    orbit: {orbit}")
    for tag, item in (("pre", pre), ("flood", flood)):
        for pol in ("vv", "vh"):
            if pol not in item.assets:
                print(f"    {item.id} has no {pol.upper()} band, skipping")
                continue
            name = f"s1_{pol}_{tag}"
            with timer(name, timings):
                path = sentinel1.clip_asset(item, pol, cfg.bbox, out / f"{name}.tif")
            records.append(LayerRecord.from_raster(
                path, layer=name, source=f"Microsoft Planetary Computer: {sentinel1.COLLECTION}",
                source_id=item.id, acquired=item.datetime.isoformat(), licence=sentinel1.LICENCE,
                seconds=timings[name],
                notes=f"relative orbit {item.properties.get('sat:relative_orbit')}, "
                      f"{item.properties.get('sat:orbit_state')}; DN, uncalibrated",
            ))
    return records


def fetch_dem(cfg, out: Path, timings: dict) -> list[LayerRecord]:
    with timer("dem", timings):
        path, tiles = dem.fetch_dem(cfg.bbox, out / "dem_glo30.tif")
    return [LayerRecord.from_raster(
        path, layer="dem", source="AWS Open Data: Copernicus DEM GLO-30", source_id=",".join(tiles),
        licence=dem.LICENCE, seconds=timings["dem"],
    )]


def fetch_rain(cfg, out: Path, timings: dict) -> list[LayerRecord]:
    with timer("rain", timings):
        try:
            da = rainfall.imd_rainfall(cfg.bbox, cfg.rain_window, out.parent / "_cache" / "imd")
            licence = rainfall.IMD_LICENCE
        except Exception as e:  # IMD server is sometimes down: use the open fallback
            print(f"    IMD failed ({e!r}); trying CHIRPS fallback")
            da = rainfall.chirps_rainfall(cfg.bbox, cfg.rain_window)
            licence = rainfall.CHIRPS_LICENCE
        nc = out / "rain_daily.nc"
        da.to_netcdf(nc)
        series = rainfall.aoi_mean_series(da)
        series.to_csv(out / "rain_aoi_mean.csv", header=True)
        print(f"    peak AOI-mean rainfall: {series.max():.1f} mm on {series.idxmax()}")
    res = (float(abs(da.lon[1] - da.lon[0])), float(abs(da.lat[1] - da.lat[0]))) if da.lon.size > 1 else None
    return [LayerRecord(
        layer="rain_daily", source=da.attrs["source"], path=str(nc), licence=licence,
        acquired=f"{cfg.rain_window[0]}/{cfg.rain_window[1]}", crs="EPSG:4326", resolution=res,
        shape=tuple(da.shape), seconds=timings["rain"],
        bounds=(float(da.lon.min()), float(da.lat.min()), float(da.lon.max()), float(da.lat.max())),
    )]


def quicklook(out: Path, records: list[LayerRecord]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import rasterio

    rasters = [r for r in records if r.path.endswith(".tif")]
    has_rain = (out / "rain_aoi_mean.csv").exists()
    n = len(rasters) + int(has_rain)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
    for ax, r in zip(axes[0], rasters):
        with rasterio.open(r.path) as ds:
            a = ds.read(1, masked=True).astype("float32")
            ext = (ds.bounds.left, ds.bounds.right, ds.bounds.bottom, ds.bounds.top)
        if r.layer.startswith("s1_"):
            a = 10 * np.ma.log10(np.ma.maximum(a, 1) ** 2)  # DN -> rough dB for display only
            vmin, vmax = np.percentile(a.compressed(), [2, 98])
            ax.imshow(a, cmap="gray", vmin=vmin, vmax=vmax, extent=ext)
        else:
            ax.imshow(a, cmap="terrain", extent=ext)
        ax.set_title(f"{r.layer}\n{(r.acquired or '')[:10]}", fontsize=9)
    if has_rain:
        s = pd.read_csv(out / "rain_aoi_mean.csv", index_col=0, parse_dates=True).iloc[:, 0]
        ax = axes[0][-1]
        ax.bar(s.index, s.values)
        ax.set_title("AOI-mean daily rain (mm)", fontsize=9)
        ax.tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "quicklook.png", dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", default="kerala_2018", help="event id in configs/events/ or path to a YAML")
    ap.add_argument("--skip", nargs="*", choices=STEPS, default=[], help="steps to skip")
    args = ap.parse_args(argv)

    cfg = load_event(args.event)
    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    print(f"Event: {cfg.name}\nAOI:   {cfg.bbox}\nOut:   {out}")

    timings: dict[str, float] = {}
    records: list[LayerRecord] = []
    failed: dict[str, str] = {}
    fetchers = {"s1": fetch_s1, "dem": fetch_dem, "rain": fetch_rain}
    t_all = time.perf_counter()
    for step in STEPS:
        if step in args.skip:
            continue
        try:
            records += fetchers[step](cfg, out, timings)
        except Exception as e:
            failed[step] = repr(e)
            print(f"!! {step} failed: {e!r}")
            traceback.print_exc()
    timings["total"] = round(time.perf_counter() - t_all, 1)

    write_manifest(records, out / "manifest.json",
                   extra={"event": cfg.model_dump(mode="json"), "failed": failed, "timings_s": timings})
    with open(out / "timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "seconds"])
        w.writerows(timings.items())
    try:
        quicklook(out, records)
    except Exception as e:
        print(f"(quicklook skipped: {e!r})")

    print(f"\nDone in {timings['total']} s. {len(records)} layers written to {out}")
    if failed:
        print(f"Failed steps: {', '.join(failed)}  (see messages above)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

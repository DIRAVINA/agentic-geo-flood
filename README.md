# agentic-geo-flood

An agentic AI framework for geospatial data **discovery, retrieval and integration**, with flood
assessment as the first demonstration (research topic RES-IIRS-2026-003).

The guiding rule: **the LLM plans and chooses; deterministic code computes.** Agents (LangGraph +
a local open model through Ollama) will decide which datasets to fetch and how to combine them.
Every number (flood extent, slope, reprojection, validation) comes from GDAL / Rasterio / Xarray,
never from model output.

Everything here is free: open data, no paid LLM API, no Google Earth Engine.

## Status

| Step | What | State |
| --- | --- | --- |
| 1 | Repo skeleton + manual data fetch for one past flood (Baseline 1) | **this step** |
| 2 | Deterministic tools: S1 calibration, flood mask, slope/HAND, validation + tests | next |
| 3 | Dataset registry (PostGIS) | |
| 4 | Agent graph v0 (Planner, Discovery, Retrieval, Validator) with Ollama | |
| 5 | Streamlit demo + first evaluation numbers | |

## Default event: Kerala floods, August 2018

AOI: Alappuzha / Kuttanad and Chengannur (`[76.30, 9.20, 76.65, 9.55]`), a low-lying area that
was under water for days. Config: [`configs/events/kerala_2018.yaml`](configs/events/kerala_2018.yaml).
To study another event, copy that file, change the bbox and dates, and pass `--event <new_id>`.

## Data sources used in step 1

| Layer | Source | Account needed |
| --- | --- | --- |
| Sentinel-1 GRD, VV + VH, before and during the flood | Microsoft Planetary Computer STAC (`sentinel-1-grd`) | No |
| Copernicus DEM GLO-30 (30 m) | AWS Open Data bucket `copernicus-dem-30m` | No |
| Daily rainfall | IMD 0.25° gridded via `imdlib`; fallback CHIRPS v2.0 via NOAA ERDDAP | No |

Only the AOI is read from each cloud-optimised GeoTIFF, so a full run downloads tens of MB, not GB.
The IMD yearly rainfall file (one per year, a few tens of MB) is cached in `data/_cache/`.

## Setup

You need Python 3.10 to 3.12 and Git.

**Option A: conda (recommended, especially on Windows, because it installs GDAL cleanly)**

```bash
git clone https://github.com/DIRAVINA/agentic-geo-flood.git
cd agentic-geo-flood
conda env create -f environment.yml
conda activate geoflood
```

Install [Miniforge](https://github.com/conda-forge/miniforge) first if you don't have conda.

On Windows: run these commands in the **Miniforge Prompt** (Start menu), not plain PowerShell, and
clone into a short path such as `C:\work\agentic-geo-flood` to avoid long-path errors.

**Option B: pip + venv (fine on Linux and macOS)**

```bash
git clone https://github.com/DIRAVINA/agentic-geo-flood.git
cd agentic-geo-flood
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Check the install:

```bash
pytest -q
```

## Run step 1

```bash
python scripts/01_fetch_event_data.py                  # Kerala 2018 (default)
python scripts/01_fetch_event_data.py --skip rain      # skip a step: s1, dem, rain
```

Outputs in `data/kerala_2018/` (not committed to Git):

| File | What |
| --- | --- |
| `s1_vv_pre.tif`, `s1_vh_pre.tif`, `s1_vv_flood.tif`, `s1_vh_flood.tif` | Sentinel-1 clipped to the AOI, EPSG:4326, ~10 m, raw DN (calibration is step 2) |
| `dem_glo30.tif` | Copernicus DEM, EPSG:4326, ~30 m, metres |
| `rain_daily.nc`, `rain_aoi_mean.csv` | Daily rainfall grid and AOI-mean series |
| `manifest.json` | Provenance per layer: source, item id, date, CRS, resolution, licence, seconds |
| `timing.csv` | Seconds per step: this is **Baseline 1** (manual retrieval) for the evaluation |
| `quicklook.png` | All layers side by side, to check by eye |

The pre and flood Sentinel-1 scenes are chosen from the **same relative orbit and pass direction**,
so their backscatter can be compared directly for change detection. Open water is dark in VV, so
flooded fields should look much darker in `s1_vv_flood` than in `s1_vv_pre`.

## Repository layout

```
configs/events/        one YAML per flood event (bbox + date windows)
src/geoflood/
  config.py            loads and validates event configs
  provenance.py        per-layer provenance records (seed of the dataset registry)
  fetch/               manual fetchers; they become agent tools in later steps
    sentinel1.py
    dem.py
    rainfall.py
scripts/               runnable steps, numbered in order
tests/                 offline unit tests (pytest)
notebooks/             exploration notebooks
data/                  downloaded data (git-ignored)
```

## Licences of the data

Sentinel-1: Copernicus Sentinel data, free and open. Copernicus DEM GLO-30: © DLR e.V. 2010-2014 and
© Airbus 2014-2018, provided under COPERNICUS by the EU and ESA. IMD gridded rainfall: cite Pai et al.
(2014). CHIRPS: Funk et al. (2015), public domain.

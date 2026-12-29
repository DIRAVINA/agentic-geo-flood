# agentic-geo-flood

A small, complete version of an agentic AI framework for finding, downloading, checking and combining
geospatial data, demonstrated on flood assessment (problem statement RES-IIRS-2026-003).

Type a request such as *"Assess the flood in Alappuzha, Kerala in August 2018"*. The system plans the work,
picks datasets, downloads them from open repositories, checks them, switches source when one fails, and produces a
flood map, a risk index and a full record of where every layer came from.

**The language model plans. Ordinary GIS code computes.** Everything is free: open data, no accounts, no paid API,
no Google Earth Engine.

![Flood assessment for Alappuzha](sample_outputs/kerala_2018/maps.png)

## How it works

![Agents](docs/figures/architecture.png)

| Agent | File | What it does |
| --- | --- | --- |
| Planning | `agents/planner.py` | Turns the request into place, dates and variables, using a local model (Ollama) or rules. Coordinates always come from `configs/places.yaml` |
| Discovery | `agents/discovery.py` | Scores every dataset in `configs/registry.yaml` by coverage, period, resolution and fitness |
| Retrieval | `agents/retrieval.py`, `connectors.py` | Downloads only the study area, with retries, cache and provenance |
| Validation | `agents/validation.py` | Opens each file and checks CRS, coverage, period and value range |
| Geo-processing | `agents/processing.py` | Puts all layers on one 20 m UTM grid and maps water from radar |
| Risk assessment | `agents/risk.py` | Combines hazard and exposure into a simple index |
| Reporting | `agents/reporting.py` | Writes maps, `summary.md`, `manifest.json` and an SQLite catalogue |

`orchestrator.py` connects them with LangGraph. Retrieval and validation form a loop: if a source fails or is rejected,
the next-best one is tried.

## Install

You need Python 3.11 or newer and an internet connection.

```bash
git clone https://github.com/DIRAVINA/agentic-geo-flood.git
cd agentic-geo-flood
python -m venv .venv
.venv\Scripts\activate            # Windows.  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Run

```bash
python run.py "Assess the flood in Alappuzha, Kerala in August 2018" --planner rules
streamlit run app/dashboard.py
```

The first run for a new place downloads the data and takes about one to two minutes. Later runs use the cache.
Results go to `outputs/`. The dashboard also shows the two finished runs in `sample_outputs/`, so it can be
demonstrated straight away.

### With the local language model (optional)

Install [Ollama](https://ollama.com/download), then:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
python run.py "Dharbanga floods July 2020, please include river levels" --planner llm
```

If Ollama is not running, the default setting (`--planner auto`) uses the rules instead.

## Data sources

| Variable | First choice | Fallback |
| --- | --- | --- |
| Rainfall | GPM IMERG daily (NASA POWER) | PERSIANN-CDR, then MERRA-2 |
| Flood water | Sentinel-1 GRD radar | Sentinel-2 optical water index |
| Elevation | Copernicus DEM GLO-30 | Copernicus DEM GLO-90 |
| Permanent water | JRC Global Surface Water | ESA WorldCover water class |
| Land cover | ESA WorldCover 2021 | ESA WorldCover 2020 |

Bhuvan, IMD and CWC are listed in the registry but have no connector yet. If a request needs one of them, the
report shows a gap.

## Results

| Test | Result |
| --- | --- |
| Alappuzha, Kerala, 21 August 2018 | 140.7 km² of new flood water |
| Darbhanga, Bihar, 23 July 2020 | 418.0 km² of new flood water (not checked against a reference) |
| Alappuzha map against a Sentinel-2 image from the next day | IoU 0.69, precision 0.85, recall 0.78 (permanent water excluded) |
| Water detection on 68 hand-labelled Sen1Floods11 tiles from India | IoU 0.51, F1 0.67 |
| 20 injected data faults | complete system: 20 of 20 recovered. Without validation: 5 of 20 |
| Planning, 22 valid requests | rules 17, Qwen3 4B 19 fully correct |
| Planning, 8 requests that must be refused | rules 8, Qwen3 4B 8 refused |

The Qwen3 result was measured after adding a check that was designed from an earlier run on the same requests, so treat
it as optimistic.

Repeat the tests with the scripts in `evaluation/`. The report is in `docs/`.

## Limits

- Floods only. Landslide and earthquake requests are refused.
- 12 study areas are defined. Add your own in `configs/places.yaml`.
- Radar misses water under trees and between buildings, so flooded settlements are under-counted.
- Flooded rice fields look the same as flood water.
- The risk index uses assumed weights and has not been calibrated against damage records.

## Data licences

Contains modified Copernicus Sentinel data (2018, 2020). Copernicus DEM: © DLR e.V. 2010-2014 and © Airbus 2014-2018,
provided under COPERNICUS by the European Union and ESA. ESA WorldCover: CC BY 4.0. JRC Global Surface Water: Pekel et al.
(2016). IMERG and MERRA-2: NASA. PERSIANN-CDR: NOAA. Test labels: Sen1Floods11, Bonafilia et al. (2020).

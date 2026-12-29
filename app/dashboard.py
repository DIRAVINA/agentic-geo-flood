"""Decision-support dashboard.   streamlit run app/dashboard.py"""

import json
import sys
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import rasterio
import rasterio.warp
import streamlit as st
from rasterio.vrt import WarpedVRT

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoflood.agents.planner import DEFAULT_MODEL, PlanError, ollama_available  # noqa: E402
from geoflood.config import OUTPUT_DIR, places  # noqa: E402
from geoflood.orchestrator import run  # noqa: E402

FLOOD = {1: ("#1f4e79", "Permanent water"), 2: ("#7fb2d9", "Water already there before"), 3: ("#d1495b", "New flood water")}
RISK = {1: ("#f3e9c6", "Low"), 2: ("#f0a04b", "Medium"), 3: ("#a4161a", "High")}


def overlay(path: Path, colors: dict):
    """RGBA image and lat/lon bounds of a class raster, for the web map."""
    with rasterio.open(path) as d, WarpedVRT(d, crs="EPSG:3857", nodata=255) as v:
        k = max(1, v.width // 1000)
        a = v.read(1, out_shape=(v.height // k, v.width // k))
        w, s, e, n = rasterio.warp.transform_bounds("EPSG:3857", "EPSG:4326", *v.bounds)
    rgba = np.zeros((*a.shape, 4), "uint8")
    for value, (hexa, _) in colors.items():
        rgba[a == value] = [*bytes.fromhex(hexa[1:]), 210]
    return rgba, [[s, w], [n, e]]


def legend(colors: dict) -> None:
    st.markdown(" ".join(f"<span style='background:{c};padding:0 .7em;border-radius:3px'>&nbsp;</span> {n} &nbsp;"
                         for c, n in colors.values()), unsafe_allow_html=True)


st.set_page_config(page_title="GeoFlood", layout="wide")
st.title("Agentic flood assessment")

runs = {p.parent.name: p.parent for base in (ROOT / "sample_outputs", OUTPUT_DIR) for p in sorted(base.glob("*/manifest.json"))}
with st.sidebar:
    st.header("New request")
    query = st.text_area("Describe the flood, place and month", "Assess the flood in Alappuzha, Kerala in August 2018")
    has_llm = ollama_available()
    planner = st.radio("Planner", ["llm", "rules"], index=0 if has_llm else 1, horizontal=True,
                       help=f"llm needs Ollama running with {DEFAULT_MODEL}")
    if not has_llm:
        st.caption(f"Ollama with {DEFAULT_MODEL} was not found, so the rule-based planner is selected.")
    if st.button("Run", type="primary"):
        try:
            with st.spinner("Agents are working. A new place takes one to two minutes."):
                state = run(query, planner=planner)
            st.session_state["run"] = Path(state["out_dir"]).name
            runs[st.session_state["run"]] = Path(state["out_dir"])
        except PlanError as e:
            st.error(f"Cannot plan this request: {e}")
        except Exception as e:
            st.error(f"The run failed: {e}")
    st.caption("Study areas: " + ", ".join(p["name"] for p in places()))
if not runs:
    st.info("Type a request on the left and press Run.")
    st.stop()

names = list(runs)
chosen = st.selectbox("Result", names, index=names.index(st.session_state.get("run", "kerala_2018"))
                      if st.session_state.get("run", "kerala_2018") in names else 0)
folder = runs[chosen]
m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
s = m["statistics"]
st.caption(f"{m['plan']['place']}, {m['plan']['start']} to {m['plan']['end']}. Request: {m['query']}")
if s:
    c = st.columns(4)
    c[0].metric("New flood water", f"{s['new_flood_km2']} km²")
    c[1].metric("Share of observed land", f"{s['new_flood_percent_of_land']}%")
    c[2].metric("High risk index", f"{s.get('risk_class_km2', {}).get('high', 'n/a')} km²")
    c[3].metric("Peak daily rain", f"{s.get('rain_peak_mm', 'n/a')} mm")

tab_map, tab_fig, tab_data, tab_log = st.tabs(["Map", "Figures", "Data and provenance", "Agent log"])
with tab_map:
    if (folder / "water_class.tif").exists():
        b = m["plan"]["bbox"]
        fmap = folium.Map([(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=11, tiles="OpenStreetMap")
        for f, name, colors, show in (("water_class.tif", "Flood map", FLOOD, True), ("risk_class.tif", "Risk index", RISK, False)):
            if (folder / f).exists():
                img, bounds = overlay(folder / f, colors)
                folium.raster_layers.ImageOverlay(img, bounds, name=name, show=show).add_to(fmap)
        folium.LayerControl(collapsed=False).add_to(fmap)
        legend(FLOOD)
        st.components.v1.html(fmap.get_root().render(), height=600)
        st.caption("Risk index (off by default): cream = low, orange = medium, dark red = high. It uses assumed weights.")
with tab_fig:
    if (folder / "maps.png").exists():
        st.image(str(folder / "maps.png"))
with tab_data:
    st.subheader("Datasets used")
    st.dataframe(pd.DataFrame([{"variable": l["variable"], "dataset": l["title"], "repository": l["repository"],
                                "acquired": ", ".join(l["acquired"]) or "static", "CRS": l["crs"], "status": l["status"],
                                "licence": l["licence"]} for l in m["layers"]]), hide_index=True)
    for v, why in m["gaps"].items():
        st.warning(f"{v}: {why}")
    st.subheader("All candidates and their scores")
    st.dataframe(pd.DataFrame([{"variable": v, **r} for v, rows in m["discovery"].items() for r in rows]), hide_index=True)
with tab_log:
    st.code("\n".join(m["log"]))
    st.json(m["timings_s"])

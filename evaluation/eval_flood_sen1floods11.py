"""Test 2: accuracy of the radar water detector on Sen1Floods11 hand-labelled chips (Bonafilia et al., 2020).

Runs the project's own `radar_water` function on real Sentinel-1 chips and compares with human labels.
Downloads about 1.7 MB per chip.   python evaluation/eval_flood_sen1floods11.py [India|all]
"""
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests
from _common import save, scores
from rasterio.io import MemoryFile

from geoflood.agents.processing import radar_water, water_threshold

B = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/"
region = sys.argv[1] if len(sys.argv) > 1 else "India"
listing = requests.get("https://storage.googleapis.com/storage/v1/b/sen1floods11/o", timeout=60, params={
    "prefix": "v1.1/data/flood_events/HandLabeled/S1Hand/" + ("" if region == "all" else region), "maxResults": 1000}).json()
chips = [re.sub(r"_S1Hand\.tif$", "", i["name"].split("/")[-1]) for i in listing["items"]]


def read(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    with MemoryFile(r.content) as m, m.open() as d:
        return d.read(1)


def load(c):
    return c, read(f"{B}S1Hand/{c}_S1Hand.tif").astype("float32"), read(f"{B}LabelHand/{c}_LabelHand.tif")


with ThreadPoolExecutor(16) as ex:
    data = list(ex.map(load, chips))
events = defaultdict(list)
for c, vv, _ in data:
    events[c.split("_")[0]].append(vv[np.isfinite(vv)][::7])
# one threshold per event, as the pipeline uses one threshold per study area
event_t = {e: water_threshold(np.concatenate(v)) for e, v in events.items()}
conf = defaultdict(lambda: np.zeros(4, "int64"))
for c, vv, lab in data:
    e, ok = c.split("_")[0], (lab >= 0) & np.isfinite(vv)
    for method, t in (("automatic threshold per event (used in this project)", event_t[e]), ("fixed threshold -16 dB", -16.0),
                      ("automatic threshold per chip", None)):
        w = radar_water(vv, t)[0]
        k = np.array([(w & (lab == 1))[ok].sum(), (w & (lab == 0))[ok].sum(), (~w & (lab == 1))[ok].sum(), (~w & (lab == 0))[ok].sum()])
        conf[method, "all chips"] += k
        if region == "all":
            conf[method, e] += k
out = {"chips": len(chips), "region": region, "event_thresholds_db": {k: round(v, 2) for k, v in event_t.items()},
       "results": [{"method": m, "subset": s, **scores(*k)} for (m, s), k in conf.items()]}
for r in out["results"]:
    print(r)
print(out["event_thresholds_db"])
save(f"flood_sen1floods11_{region}.json", out)

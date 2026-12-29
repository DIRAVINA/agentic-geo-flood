"""Test 3: compare the Kerala radar flood map (21 Aug 2018) with an independent optical image (22 Aug 2018).

Run `python run.py --planner rules --name kerala_2018` first.
"""
from datetime import date

import numpy as np
import rasterio
from _common import ROOT, save, scores

from geoflood.config import CACHE_DIR
from geoflood.connectors import s2_water

bbox = (76.30, 9.20, 76.65, 9.55)
with rasterio.open(ROOT / "outputs" / "kerala_2018" / "water_class.tif") as d:
    c = d.read(1)
files, ids, day, extra = s2_water(bbox, date(2018, 8, 1), date(2018, 8, 31), CACHE_DIR / "s2_reference_kerala", peak=date(2018, 8, 21))
with rasterio.open(files["water"]) as d:
    opt = d.read(1)


def conf(sel, radar):
    r, o = radar[sel], opt[sel] == 1
    return scores((r & o).sum(), (r & ~o).sum(), (~r & o).sum(), (~r & ~o).sum())


clear = (opt != 255) & (c != 255)
land = clear & (c != 1)
res = {"optical_scene": ids[0], "optical_date": day[0], "clear_fraction": extra["clear_fraction"],
       "all water, permanent water excluded": conf(land, np.isin(c, (2, 3))),
       "all water, whole study area": conf(clear, np.isin(c, (1, 2, 3)))}
for k, v in res.items():
    print(k, v)
save("kerala_vs_sentinel2.json", res)

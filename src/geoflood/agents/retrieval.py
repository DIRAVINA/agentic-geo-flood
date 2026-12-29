"""Data Retrieval Agent: runs one connector, with retries, caching and provenance."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ..config import CACHE_DIR, registry
from ..connectors import CONNECTORS, NoData
from ..schemas import Layer, Plan


def retrieve(dataset_id: str, plan: Plan, peak: date | None = None, fault: str | None = None, attempts: int = 2) -> Layer:
    """Download one dataset (or reuse the cached copy). `fault` is for the robustness test only."""
    d = next(x for x in registry() if x["id"] == dataset_id)
    key = hashlib.sha1(json.dumps([dataset_id, plan.bbox, str(plan.start), str(plan.end),
                                   str(peak) if d["variable"] == "flood_radar" else ""]).encode()).hexdigest()[:10]
    out = CACHE_DIR / f"{dataset_id}_{key}"
    if fault == "down":
        raise ConnectionError("injected fault: repository does not answer")
    meta = out / "layer.json"
    if meta.exists():
        layer = Layer.model_validate_json(meta.read_text(encoding="utf-8"))
        # paths are rebuilt so that a cache copied from another computer still works
        layer.files = {k: str(out / Path(p.replace("\\", "/")).name) for k, p in layer.files.items()}
        layer.extra["cached"] = True
        return _inject(layer, fault, out)
    t0, last = time.perf_counter(), None
    for i in range(attempts):
        try:
            files, ids, acquired, extra = CONNECTORS[d["connector"]](plan.bbox, plan.start, plan.end, out, peak=peak,
                                                                    geoid_m=plan.geoid_m)
            break
        except NoData:
            raise  # the repository answered: retrying will not help
        except Exception as e:  # network errors: wait and retry
            last = e
            time.sleep(2 * i + 1)
    else:
        raise ConnectionError(f"{type(last).__name__}: {last}") from last
    crs = res = None
    first = next(iter(files.values()))
    if first.endswith(".tif"):
        with rasterio.open(first) as r:
            crs, res = r.crs.to_string(), abs(r.res[0])
    layer = Layer(variable=d["variable"], dataset_id=dataset_id, title=d["title"], repository=d["repository"],
                  licence=d["licence"], files=files, source_ids=ids, acquired=acquired, crs=crs, resolution=res,
                  seconds=round(time.perf_counter() - t0, 1), extra=extra)
    meta.write_text(layer.model_dump_json(indent=2), encoding="utf-8")
    return _inject(layer, fault, out)


def _inject(layer: Layer, fault: str | None, out: Path) -> Layer:
    """Damage a copy of the data in one specific way, to test whether the validator notices."""
    if fault is None:
        return layer
    bad = out.parent / f"{out.name}_fault_{fault}"
    shutil.copytree(out, bad, dirs_exist_ok=True)
    layer = layer.model_copy(deep=True, update={"files": {k: str(bad / Path(p).name) for k, p in layer.files.items()}})
    for p in layer.files.values():
        if p.endswith(".csv"):
            s = pd.read_csv(p)
            if fault == "empty":
                s.iloc[:, 1] = np.nan
            elif fault == "wrong_area":  # a file for another period stands in for "wrong extent" in a time series
                s["date"] = (pd.to_datetime(s["date"]) - pd.Timedelta(days=365)).dt.strftime("%Y-%m-%d")
            elif fault == "bad_values":
                s.iloc[:, 1] = -9999.0
            s.to_csv(p, index=False)
        else:
            with rasterio.open(p) as r:
                a, prof = r.read(1), r.profile
            if fault == "empty":
                nd = prof["nodata"] if prof["nodata"] is not None else 0
                prof["nodata"], a = nd, np.full_like(a, nd)
            elif fault == "wrong_area":
                t = prof["transform"]
                prof["transform"] = rasterio.Affine(t.a, t.b, t.c + 3 * t.a * a.shape[1], t.d, t.e, t.f)
            elif fault == "bad_values":
                prof.update(dtype="float32", nodata=None)
                a = np.full(a.shape, 32000, "float32")
            with rasterio.open(p, "w", **prof) as r:
                r.write(a, 1)
    return layer

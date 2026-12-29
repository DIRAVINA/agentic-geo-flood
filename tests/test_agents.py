"""Offline tests: no network and no language model needed."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from geoflood import orchestrator
from geoflood.agents import discovery, planner, processing, retrieval, risk, validation
from geoflood.config import find_place, places, registry
from geoflood.connectors import CONNECTORS, _geolocate, _tiles, analysis_grid
from geoflood.schemas import Layer

Q = "Assess the flood in Alappuzha, Kerala in August 2018"


# ---------------------------------------------------------------- planning
def test_rules_plan():
    p = planner.plan_with_rules(Q)
    assert p.place == "Alappuzha, Kerala" and p.bbox == (76.30, 9.20, 76.65, 9.55)
    assert (p.start, p.end) == (date(2018, 8, 1), date(2018, 8, 31))
    assert "river_discharge" not in p.variables


@pytest.mark.parametrize("text, expected", [
    ("2020-07-10 to 2020-08-05", (date(2020, 7, 10), date(2020, 8, 5))),
    ("10 to 30 June 2022", (date(2022, 6, 10), date(2022, 6, 30))),
    ("July to August 2023", (date(2023, 7, 1), date(2023, 8, 31))),
    ("in Feb 2020", (date(2020, 2, 1), date(2020, 2, 29))),
    ("last summer", None),
])
def test_dates(text, expected):
    assert planner.parse_dates(text) == expected


@pytest.mark.parametrize("query, message", [
    ("Map landslides in Haridwar in August 2023", "only flood"),
    ("Flood map for August 2018", "no study area"),
    ("Assess the flood in Alappuzha", "no period"),
    ("Flood in Patna in August 2031", "future"),
])
def test_bad_requests_are_refused(query, message):
    with pytest.raises(planner.PlanError, match=message):
        planner.plan_with_rules(query)


def test_model_cannot_invent_a_place(monkeypatch):
    answers = iter([{"hazard": "flood", "place": "Atlantis", "start_date": "2018-08-01", "end_date": "2018-08-31", "variables": []}] * 2)
    monkeypatch.setattr(planner, "ask_llm", lambda *a: next(answers))
    with pytest.raises(planner.PlanError, match="Atlantis"):
        planner.plan_with_llm("Flood in Atlantis, August 2018")


def test_model_gets_one_correction(monkeypatch):
    good = {"hazard": "flood", "place": "Patna", "start_date": "2019-09-01", "end_date": "2019-09-30", "variables": []}
    answers = iter([{**good, "start_date": "2019-10-30"}, good])
    monkeypatch.setattr(planner, "ask_llm", lambda *a: next(answers))
    p = planner.plan_with_llm("Patna flood, September 2019")
    assert p.start == date(2019, 9, 1) and "rejected" in p.notes[0]


@pytest.mark.parametrize("query, message", [("Assess the flood in Patna", "does not mention the year"),
                                            ("Map landslides in Patna in August 2023", "landslide")])
def test_model_output_must_match_the_request(monkeypatch, query, message):
    answer = {"hazard": "flood", "place": "Patna", "start_date": "2023-08-01", "end_date": "2023-08-31", "variables": []}
    monkeypatch.setattr(planner, "ask_llm", lambda *a: answer)
    with pytest.raises(planner.PlanError, match=message):
        planner.plan_with_llm(query)


def test_specific_place_beats_state_alias():
    assert find_place("Patna, Bihar")["name"] == "Patna"
    assert find_place("somewhere in Bihar")["name"] == "Darbhanga"
    assert find_place("Alapuzha")["name"] == "Alappuzha"


# ---------------------------------------------------------------- registry and discovery
def test_registry_is_consistent():
    for d in registry():
        assert d["connector"] is None and d["access_note"] or d["connector"] in CONNECTORS
    assert len({d["id"] for d in registry()}) == len(registry())
    assert all(-120 < p["geoid_m"] < 90 for p in places())


def test_discovery_ranks_radar_first_and_reports_gaps():
    p = planner.plan_with_rules(Q + " with river discharge")
    c = discovery.discover(p)
    assert c["flood_radar"][0]["id"] == "s1_grd_aws"
    assert c["elevation"][0]["id"] == "cop_dem_30"
    assert all(r["score"] == 0 for r in c["river_discharge"])


def test_discovery_respects_dataset_period():
    p = planner.plan_with_rules("Flood in Chennai, December 2015")
    rows = {r["id"]: r for r in discovery.discover(p)["flood_radar"]}
    assert rows["s1_grd_aws"]["score"] > 0 and rows["s2_l2a_cogs"]["score"] == 0


# ---------------------------------------------------------------- processing
def test_otsu_separates_water_from_land():
    rng = np.random.default_rng(0)
    db = rng.normal(-7, 1.5, (200, 200)).astype("float32")
    db[50:120, 50:150] = rng.normal(-20, 1.5, (70, 100))
    mask, t = processing.radar_water(db)
    truth = np.zeros_like(mask)
    truth[50:120, 50:150] = True
    assert -18 < t < -9
    assert (mask & truth).sum() / (mask | truth).sum() > 0.95


def test_slope_of_a_plane():
    x = np.arange(50) * 20.0
    assert processing.slope_degrees(np.tile(x * 0.1, (50, 1))).mean() == pytest.approx(np.degrees(np.arctan(0.1)), abs=0.01)


def test_radar_geolocation_accounts_for_height():
    pts = [{"line": 1000.0 * i, "pixel": 1000.0 * j, "longitude": 76 + 0.09 * j, "latitude": 10 - 0.09 * i,
            "height": 400.0, "incidenceAngle": 45.0} for i in range(6) for j in range(6)]
    (r, c), err = _geolocate(pts, np.array([[76.18]]), np.array([[9.82]]), np.array([[400.0]]))
    assert (r[0, 0], c[0, 0]) == (pytest.approx(2000, abs=0.5), pytest.approx(2000, abs=0.5)) and err < 1e-3
    (_, low), _ = _geolocate(pts, np.array([[76.18]]), np.array([[9.82]]), np.array([[0.0]]))
    assert low[0, 0] - c[0, 0] == pytest.approx(40, abs=0.1)  # 400 m lower at 45 degrees = 400 m = 40 pixels


def test_grid_and_tiles():
    crs, tr, h, w = analysis_grid((76.30, 9.20, 76.65, 9.55))
    assert crs == "EPSG:32643" and tr.a == 20 and 1900 < h < 2000 and 1900 < w < 2000
    assert _tiles((76.3, 9.2, 76.65, 9.55), 3) == [(9, 75)]
    assert _tiles((85.8, 26.0, 86.15, 26.3), 1) == [(25, 85), (25, 86), (26, 85), (26, 86)]


def test_risk_statistics():
    c = np.zeros((100, 100), "uint8")
    c[:50] = processing.FLOOD
    c[90:] = processing.PERMANENT
    a = {"water_class": c, "landcover": np.full(c.shape, 50), "permanent": c == processing.PERMANENT, "elevation": np.zeros(c.shape),
         "slope": np.zeros(c.shape), "water_distance": np.zeros(c.shape)}
    out, s = risk.assess(a)
    assert s["new_flood_km2"] == 2.0 and s["permanent_water_km2"] == 0.4  # 400 m2 per cell
    assert out["risk_class"][0, 0] == 3 and out["risk_class"][95, 0] == 0


# ---------------------------------------------------------------- validation and recovery
def _raster(path, value=5.0, crs="EPSG:4326", lon=76.30):
    with rasterio.open(path, "w", driver="GTiff", height=35, width=35, count=1, dtype="float32", crs=crs,
                       transform=from_origin(lon, 9.55, 0.01, 0.01), nodata=-9999) as d:
        d.write(np.full((35, 35), value, "float32"), 1)
    return str(path)


def _layer(variable, dataset_id, **files):
    return Layer(variable=variable, dataset_id=dataset_id, title="", repository="", licence="", files=files)


def test_validator_checks_the_file(tmp_path):
    p = planner.plan_with_rules(Q)
    assert validation.validate(_layer("elevation", "x", dem=_raster(tmp_path / "a.tif")), p)[0]
    for name, kw in {"far": {"lon": 80}, "empty": {"value": -9999}, "range": {"value": 32000}, "nocrs": {"crs": None}}.items():
        ok, checks = validation.validate(_layer("elevation", "x", dem=_raster(tmp_path / f"{name}.tif", **kw)), p)
        assert not ok, name


def test_recovery_uses_next_source(tmp_path, monkeypatch):
    """First elevation source is down, second returns the wrong area: the gap is reported, nothing is invented."""
    calls = []

    def fake(dataset_id, plan, peak=None, fault=None):
        v = next(d["variable"] for d in registry() if d["id"] == dataset_id)
        calls.append((dataset_id, peak))
        if dataset_id == "cop_dem_30":
            raise ConnectionError("down")
        if v == "rainfall":
            days = pd.date_range(plan.start, plan.end)
            f = tmp_path / "r.csv"
            pd.DataFrame({"date": days, "rain_mm": [90.0 if d.day == 15 else 1.0 for d in days]}).to_csv(f, index=False)
            return _layer(v, dataset_id, csv=str(f))
        if v == "elevation":
            return _layer(v, dataset_id, dem=_raster(tmp_path / "far.tif", lon=80))
        raise ConnectionError("offline test")

    monkeypatch.setattr(retrieval, "retrieve", fake)
    s = orchestrator.run(Q, planner="rules", report=False)
    assert set(s["accepted"]) == {"rainfall"} and set(s["gaps"]) == {"flood_radar", "elevation", "permanent_water", "landcover"}
    assert [c for c, _ in calls if c.startswith("cop")] == ["cop_dem_30", "cop_dem_90"]
    assert ("s1_grd_aws", date(2018, 8, 15)) in calls  # radar search used the rainfall peak

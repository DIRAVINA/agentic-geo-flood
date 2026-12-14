from datetime import date

import pytest
from pydantic import ValidationError

from geoflood.config import EventConfig, load_event
from geoflood.fetch.dem import tile_name, tile_names


def test_default_event_loads():
    cfg = load_event("kerala_2018")
    assert cfg.id == "kerala_2018"
    assert cfg.flood_window[0] <= cfg.flood_peak <= cfg.flood_window[1]
    assert cfg.window_str(cfg.flood_window) == "2018-08-15/2018-08-24"


def _base(**kw):
    d = dict(
        id="x", name="x", bbox=[76.3, 9.2, 76.6, 9.5],
        pre_window=["2018-07-01", "2018-08-08"], flood_window=["2018-08-15", "2018-08-24"],
        flood_peak="2018-08-17", rain_window=["2018-08-01", "2018-08-31"],
    )
    d.update(kw)
    return d


@pytest.mark.parametrize("bad", [
    {"bbox": [76.6, 9.2, 76.3, 9.5]},             # min > max
    {"bbox": [70.0, 5.0, 80.0, 15.0]},             # too large
    {"pre_window": ["2018-08-01", "2018-08-20"]},  # overlaps flood window
    {"flood_peak": "2018-09-01"},                  # peak outside window
])
def test_bad_configs_rejected(bad):
    with pytest.raises(ValidationError):
        EventConfig.model_validate(_base(**bad))


def test_dem_tile_names():
    assert tile_name(9, 76) == "Copernicus_DSM_COG_10_N09_00_E076_00_DEM"
    assert tile_name(-1, -60) == "Copernicus_DSM_COG_10_S01_00_W060_00_DEM"
    assert tile_names((76.3, 9.2, 76.65, 9.55)) == ["Copernicus_DSM_COG_10_N09_00_E076_00_DEM"]
    assert len(tile_names((76.5, 9.5, 77.5, 10.5))) == 4

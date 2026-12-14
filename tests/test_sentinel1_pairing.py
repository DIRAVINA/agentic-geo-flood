"""Offline test of the pre/flood scene pairing logic (no network)."""

from datetime import date, datetime, timezone

import pystac
import pytest

from geoflood.fetch import sentinel1

BBOX = (76.3, 9.2, 76.65, 9.55)
FOOTPRINT = {"type": "Polygon", "coordinates": [[[76, 9], [77, 9], [77, 10], [76, 10], [76, 9]]]}


def _item(i, day, orbit, state="descending"):
    it = pystac.Item(
        id=f"S1_{i}", geometry=FOOTPRINT, bbox=[76, 9, 77, 10],
        datetime=datetime(2018, 8, day, 0, 30, tzinfo=timezone.utc),
        properties={"sat:relative_orbit": orbit, "sat:orbit_state": state},
    )
    it.add_asset("vv", pystac.Asset(href="x"))
    return it


def test_pairs_same_orbit(monkeypatch):
    pre = [_item("a", 1, 63), _item("b", 5, 19), _item("c", 7, 63, "ascending")]
    flood = [_item("d", 16, 19), _item("e", 21, 63)]

    def fake_search(bbox, window):
        return pre if window[0].month == 7 else flood

    monkeypatch.setattr(sentinel1, "search", fake_search)
    p, f = sentinel1.pick_pair(BBOX, (date(2018, 7, 1), date(2018, 8, 8)),
                               (date(2018, 8, 15), date(2018, 8, 24)), date(2018, 8, 17))
    assert f.id == "S1_d"  # closest to peak
    assert p.id == "S1_b"  # same orbit 19, descending


def test_no_matching_orbit_raises(monkeypatch):
    monkeypatch.setattr(sentinel1, "search", lambda b, w: [_item("a", 1, 1)] if w[0].month == 7 else [_item("d", 16, 2)])
    with pytest.raises(RuntimeError, match="same relative orbit"):
        sentinel1.pick_pair(BBOX, (date(2018, 7, 1), date(2018, 8, 8)),
                            (date(2018, 8, 15), date(2018, 8, 24)), date(2018, 8, 17))

"""Event configuration: one YAML file per flood event in configs/events/."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
EVENTS_DIR = REPO_ROOT / "configs" / "events"
DATA_DIR = REPO_ROOT / "data"


class EventConfig(BaseModel):
    """A past flood event: where (bbox) and when (date windows)."""

    id: str
    name: str
    region: str = ""
    bbox: tuple[float, float, float, float]
    pre_window: tuple[date, date]
    flood_window: tuple[date, date]
    flood_peak: date
    rain_window: tuple[date, date]

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, v: tuple[float, float, float, float]):
        min_lon, min_lat, max_lon, max_lat = v
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            raise ValueError(f"bbox must be [min_lon, min_lat, max_lon, max_lat], got {v}")
        if (max_lon - min_lon) > 2 or (max_lat - min_lat) > 2:
            raise ValueError("bbox is larger than 2 x 2 degrees; keep the AOI small for step 1")
        return v

    @field_validator("pre_window", "flood_window", "rain_window")
    @classmethod
    def _check_window(cls, v: tuple[date, date]):
        if v[0] > v[1]:
            raise ValueError(f"window start {v[0]} is after end {v[1]}")
        return v

    @model_validator(mode="after")
    def _check_order(self):
        if self.pre_window[1] >= self.flood_window[0]:
            raise ValueError("pre_window must end before flood_window starts")
        if not (self.flood_window[0] <= self.flood_peak <= self.flood_window[1]):
            raise ValueError("flood_peak must fall inside flood_window")
        return self

    @property
    def out_dir(self) -> Path:
        return DATA_DIR / self.id

    @staticmethod
    def window_str(w: tuple[date, date]) -> str:
        """STAC datetime range string, e.g. '2018-08-15/2018-08-24'."""
        return f"{w[0].isoformat()}/{w[1].isoformat()}"


def load_event(name_or_path: str | Path) -> EventConfig:
    """Load an event by id (e.g. 'kerala_2018') or by path to a YAML file."""
    p = Path(name_or_path)
    if not p.suffix:
        p = EVENTS_DIR / f"{name_or_path}.yaml"
    with open(p, encoding="utf-8") as f:
        return EventConfig.model_validate(yaml.safe_load(f))

"""Shared data structures passed between agents."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, model_validator

VARIABLES = ("rainfall", "flood_radar", "elevation", "permanent_water", "landcover", "river_discharge")
#: Layers a flood assessment needs. River discharge is optional: used only when asked for.
FLOOD_DEFAULT = ["rainfall", "flood_radar", "elevation", "permanent_water", "landcover"]


class Plan(BaseModel):
    """A validated request: what, where, when, and which variables."""

    hazard: Literal["flood"]
    place: str
    bbox: tuple[float, float, float, float]
    geoid_m: float = 0.0  # height of mean sea level above the WGS84 ellipsoid
    start: date
    end: date
    variables: list[str]
    planner: str = "rules"
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self):
        if self.start > self.end:
            raise ValueError("start date is after end date")
        if self.end > date.today():
            raise ValueError("the requested period is in the future; this system analyses past events")
        if (self.end - self.start).days > 124:
            raise ValueError("the period is longer than four months; ask about one flood season at most")
        unknown = set(self.variables) - set(VARIABLES)
        if unknown:
            raise ValueError(f"unknown variables: {sorted(unknown)}")
        return self


class Layer(BaseModel):
    """One retrieved dataset plus its provenance."""

    variable: str
    dataset_id: str
    title: str
    repository: str
    licence: str
    files: dict[str, str]
    source_ids: list[str] = Field(default_factory=list)
    acquired: list[str] = Field(default_factory=list)
    crs: str | None = None
    resolution: float | None = None
    seconds: float = 0.0
    status: str = "retrieved"
    checks: dict[str, str] = Field(default_factory=dict)
    extra: dict = Field(default_factory=dict)

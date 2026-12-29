"""Paths and configuration files."""

from __future__ import annotations

import difflib
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("GEOFLOOD_CACHE", ROOT / "data" / "cache"))
OUTPUT_DIR = Path(os.environ.get("GEOFLOOD_OUTPUT", ROOT / "outputs"))


@lru_cache
def registry() -> list[dict]:
    return yaml.safe_load((ROOT / "configs" / "registry.yaml").read_text(encoding="utf-8"))["datasets"]


@lru_cache
def places() -> list[dict]:
    return yaml.safe_load((ROOT / "configs" / "places.yaml").read_text(encoding="utf-8"))["places"]


def find_place(text: str) -> dict | None:
    """Look a place up by name or alias. Specific names win over state-level aliases."""
    low = text.lower()
    names = [(n.lower(), p) for p in places() for n in [p["name"], *p["aliases"]]]
    hits = [(low.find(n), p) for n, p in names if n in low]
    if hits:
        exact = [p for p in places() if p["name"].lower() in low]
        # a state alias ("Bihar") must not override a named place in it ("Patna, Bihar")
        return exact[0] if exact else min(hits, key=lambda h: h[0])[1]
    words = [w.strip(".,?!'\"") for w in low.split()]
    for w in words:
        if len(w) >= 5:
            m = difflib.get_close_matches(w, [n for n, _ in names], n=1, cutoff=0.82)
            if m:
                return next(p for n, p in names if n == m[0])
    return None

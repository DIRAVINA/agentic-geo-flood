"""Planning Agent: turns a plain-language request into a validated Plan.

Two planners share one output format:
  * `llm`   a local open model served by Ollama
  * `rules` keyword and date patterns, used without a model and as the fallback

The model only extracts what the request says. Coordinates come from configs/places.yaml, and every
field is checked before anything is downloaded, so an invented place or date stops here.
"""

from __future__ import annotations

import calendar
import json
import os
import re
from datetime import date

import requests

from ..config import find_place
from ..schemas import FLOOD_DEFAULT, VARIABLES, Plan

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("GEOFLOOD_MODEL", "qwen3:4b-instruct-2507-q4_K_M")


class PlanError(ValueError):
    """The request cannot be turned into a valid plan; the message says what is missing."""


MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS |= {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m} | {"sept": 9}
_M = "|".join(sorted(MONTHS, key=len, reverse=True))
KEYWORDS = {
    "rainfall": r"rain|precipitation",
    "flood_radar": r"satellite|sentinel|radar|\bsar\b|inundat|flood (extent|map)|water extent",
    "elevation": r"elevation|\bdem\b|terrain|slope|topograph",
    "permanent_water": r"permanent water|rivers? and lakes|water bodies",
    "landcover": r"land ?cover|land ?use|crop|farmland|built.?up|exposure|affected area",
    "river_discharge": r"discharge|river (level|flow|gauge)|stream ?flow",
}
FLOOD_WORDS = r"flood|inundat|submerg|under ?water|deluge|waterlog"
OTHER_HAZARDS = r"landslide|earthquake|seismic|cyclone wind|wildfire|forest fire|drought|tsunami"


def parse_dates(text: str) -> tuple[date, date] | None:
    t = text.lower()
    iso = [date.fromisoformat(d) for d in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", t)]
    if len(iso) >= 2:
        return iso[0], iso[1]
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:to|-|–|until|and)\s*(\d{{1,2}})(?:st|nd|rd|th)?\s+({_M})\w*,?\s+(\d{{4}})", t)
    if m:
        return date(int(m[4]), MONTHS[m[3]], int(m[1])), date(int(m[4]), MONTHS[m[3]], int(m[2]))
    m = re.search(rf"\b({_M})\b(?:\s+\d{{4}})?\s*(?:to|-|–|and|until)\s*({_M})\b,?\s+(\d{{4}})", t)
    if m:
        y, a, b = int(m[3]), MONTHS[m[1]], MONTHS[m[2]]
        return date(y, a, 1), date(y, b, calendar.monthrange(y, b)[1])
    m = re.search(rf"\b({_M})\b,?\s+(\d{{4}})", t)
    if m:
        y, a = int(m[2]), MONTHS[m[1]]
        return date(y, a, 1), date(y, a, calendar.monthrange(y, a)[1])
    return None


def check_against_request(raw: dict, query: str) -> None:
    """Refuse model output that the request does not support: another hazard, or a year nobody mentioned."""
    low = query.lower()
    other = re.search(OTHER_HAZARDS, low)
    if other and not re.search(FLOOD_WORDS, low):
        raise PlanError(f"only flood assessment is implemented; the request is about '{other[0]}'")
    for d in (raw.get("start_date"), raw.get("end_date")):
        if d and not re.search(rf"\b{d[:4]}\b|['’]{d[2:4]}\b", query):
            raise PlanError(f"the request does not mention the year {d[:4]}; add a month and year such as August 2018")


def _variables(found) -> list[str]:
    """Requested variables, completed with the layers a flood assessment always needs."""
    return [v for v in VARIABLES if v in set(found) | set(FLOOD_DEFAULT)]


def build_plan(raw: dict, planner: str, query: str = "") -> Plan:
    """Check extracted fields and turn them into a Plan. Shared by both planners."""
    if (raw.get("hazard") or "").lower() != "flood":
        raise PlanError(f"only flood assessment is implemented; the request looks like '{raw.get('hazard')}'")
    if not raw.get("place"):
        raise PlanError("no study area was given; name a place such as Alappuzha or Darbhanga")
    place = find_place(str(raw["place"]))
    if place is None:
        raise PlanError(f"'{raw['place']}' is not in configs/places.yaml; add its bounding box there first")
    if not (raw.get("start_date") and raw.get("end_date")):
        raise PlanError("no period was given; add a month and year such as August 2018")
    try:
        plan = Plan(hazard="flood", place=f"{place['name']}, {place['state']}", bbox=place["bbox"], geoid_m=place["geoid_m"],
                    start=raw["start_date"], end=raw["end_date"], variables=_variables(raw.get("variables") or []),
                    planner=planner)
        if place["name"].lower() not in f"{raw['place']} {query}".lower():
            plan.notes.append(f"'{raw['place']}' was mapped to the study area {place['name']}")
        return plan
    except ValueError as e:
        msg = e.errors()[0]["msg"] if hasattr(e, "errors") else str(e)
        raise PlanError(msg.removeprefix("Value error, ")) from e


def plan_with_rules(query: str) -> Plan:
    low = query.lower()
    other = re.search(OTHER_HAZARDS, low)
    hazard = "flood" if re.search(FLOOD_WORDS, low) else other[0] if other else None
    if hazard is None and any(re.search(p, low) for p in KEYWORDS.values()):
        hazard = "flood"
    dates = parse_dates(query)
    place = find_place(query)
    return build_plan({"hazard": hazard, "place": place and place["name"],
                       "start_date": dates and dates[0].isoformat(), "end_date": dates and dates[1].isoformat(),
                       "variables": [v for v, p in KEYWORDS.items() if re.search(p, low)]}, "rules", query)


SCHEMA = {
    "type": "object",
    "properties": {
        "hazard": {"type": "string", "enum": ["flood", "landslide", "earthquake", "drought", "wildfire", "other"]},
        "place": {"type": ["string", "null"]},
        "start_date": {"type": ["string", "null"]},
        "end_date": {"type": ["string", "null"]},
        "variables": {"type": "array", "items": {"type": "string", "enum": list(VARIABLES)}},
    },
    "required": ["hazard", "place", "start_date", "end_date", "variables"],
}
PROMPT = """You extract the parameters of a disaster-mapping request. Today is {today}.
Return JSON with:
- hazard: the hazard the user asks about
- place: the town, district, river basin or state named in the request, spelled correctly. null if none is named.
- start_date, end_date: the period as YYYY-MM-DD. For a month, use its first and last day. For a well-known
  event without a date, use the month it happened. null if the period cannot be determined.
- variables: only the data types the user explicitly mentions. rainfall = rain; flood_radar = satellite images,
  radar or flood extent; elevation = terrain, DEM or slope; permanent_water = rivers and lakes;
  landcover = land use, crops or built-up areas; river_discharge = river flow, level or discharge.
Never invent a place or a date that the request does not support."""


def ollama_available(model: str = DEFAULT_MODEL) -> bool:
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3).json()["models"]
        return any(m["name"].removesuffix(":latest") == model.removesuffix(":latest") for m in tags)
    except (requests.RequestException, KeyError, ValueError):
        return False


def ask_llm(query: str, model: str, feedback: str = "") -> dict:
    messages = [{"role": "system", "content": PROMPT.format(today=date.today())}, {"role": "user", "content": query}]
    if feedback:
        messages.append({"role": "user", "content": f"Your last answer was rejected: {feedback}. Correct it."})
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
        "model": model, "messages": messages, "stream": False, "format": SCHEMA, "think": False,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 300}})
    if r.status_code == 400 and "think" in r.text:  # models without a thinking mode reject the flag
        r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
            "model": model, "messages": messages, "stream": False, "format": SCHEMA,
            "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 300}})
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def plan_with_llm(query: str, model: str = DEFAULT_MODEL) -> Plan:
    """Ask the model, check the answer, and allow one correction."""
    feedback = ""
    for attempt in range(2):
        try:
            raw = ask_llm(query, model, feedback)
            check_against_request(raw, query)
            plan = build_plan(raw, f"llm:{model}", query)
            if attempt:
                plan.notes.append(f"first model answer was rejected: {feedback}")
            return plan
        except PlanError as e:
            feedback = str(e)
        except (json.JSONDecodeError, KeyError) as e:
            feedback = f"not valid JSON ({e})"
    raise PlanError(feedback)


def make_plan(query: str, planner: str = "auto", model: str = DEFAULT_MODEL) -> Plan:
    """`auto` uses the local model when Ollama is running and the rules otherwise."""
    if planner == "rules" or (planner == "auto" and not ollama_available(model)):
        return plan_with_rules(query)
    try:
        return plan_with_llm(query, model)
    except (requests.RequestException, PlanError) as e:
        if planner == "llm":
            raise
        plan = plan_with_rules(query)  # raises PlanError itself if the request really is incomplete
        plan.notes.append(f"local model not used: {e}")
        return plan

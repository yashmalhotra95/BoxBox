"""The agent's tools: SQL over the F1 database, search over race reports, and
the PitWall prediction model (Project 1) called over HTTP."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

from . import config, database
from .retrieval import Retriever

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "Run one read-only SQLite SELECT over every Formula 1 race since 1950 "
                "(results, qualifying, standings, pit stops, safety cars, red flags). Use it for "
                "anything that needs exact numbers, counts, rankings or lists. Max 50 rows.\n"
                + database.SCHEMA_DOC),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "A single SELECT statement"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_race_reports",
            "description": (
                "Search written reports of every Grand Prix: winner, pole, podium, retirements "
                "and their causes, biggest climbers, pit-stop strategy, safety cars, red flags, "
                "and the championship situation afterwards. Use it to explain what happened in "
                "a race or to find a race from a description. Returns the 4 best matches."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, in plain words"},
                    "year": {"type": "integer", "description": "Optional season to restrict to"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_race",
            "description": (
                "Get win probabilities for every driver in an upcoming or recent race from the "
                "PitWall machine-learning model. Use it for questions about who will or might win. "
                "Leave race empty for the next race."),
            "parameters": {
                "type": "object",
                "properties": {
                    "race": {"type": "string", "description": "Race name, e.g. 'Abu Dhabi Grand Prix'"},
                    "year": {"type": "integer", "description": "Season, if not the current one"},
                },
            },
        },
    },
]


class ToolError(Exception):
    pass


class Tools:
    def __init__(self, retriever: Retriever | None = None, pitwall_url: str = config.PITWALL_URL,
                 http_get=None):
        self.retriever = retriever or Retriever.load()
        self.pitwall_url = pitwall_url
        self._http_get = http_get or _http_get_json

    def call(self, name: str, args: dict) -> dict:
        fn = {"run_sql": self.run_sql, "search_race_reports": self.search_race_reports,
              "predict_race": self.predict_race}.get(name)
        if fn is None:
            raise ToolError(f"Unknown tool '{name}'.")
        return fn(**args)

    # ------------------------------------------------------------------ tools
    def run_sql(self, query: str) -> dict:
        try:
            return database.run_query(query)
        except database.SQLError as e:
            raise ToolError(f"SQL error: {e}") from e

    def search_race_reports(self, query: str, year: int | None = None) -> dict:
        hits = self.retriever.search(query, k=4, year=year)
        return {"reports": [{"id": h.doc["id"], "title": h.doc["title"], "date": h.doc["date"],
                             "text": h.doc["text"]} for h in hits]}

    def predict_race(self, race: str | None = None, year: int | None = None) -> dict:
        if not self.pitwall_url:
            raise ToolError("The prediction service is not configured (PITWALL_URL is not set).")
        races = self._http_get(f"{self.pitwall_url}/api/races")
        cands = races
        if year:
            cands = [r for r in cands if r["year"] == int(year)]
        if race:
            words = [w for w in re.findall(r"\w+", race.lower()) if w not in {"grand", "prix", "gp", "the"}]
            cands = [r for r in cands
                     if all(w in f"{r['name']} {r['circuit']} {r['country']}".lower() for w in words)]
        if not cands:
            raise ToolError(f"No race matching '{race or ''} {year or ''}' in the prediction service.")
        pick = (sorted([r for r in cands if not r["completed"]], key=lambda r: r["date"])
                or sorted(cands, key=lambda r: r["date"], reverse=True))[0]
        p = self._http_get(f"{self.pitwall_url}/api/predict/{pick['raceId']}")
        return {
            "race": f"{pick['year']} {pick['name']}", "date": pick["date"],
            "completed": pick["completed"], "mode": p["mode"], "source": p["source"],
            "actual_winner": p.get("actual_winner"),
            "top": [{"driver": e["name"], "team": e["team"], "grid": e["grid"],
                     "win_probability": e["win_probability"]} for e in p["entries"][:6]],
        }


def _http_get_json(url: str, timeout: float = 20) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "boxbox/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception as e:  # network errors surface to the agent as tool errors
        raise ToolError(f"Prediction service unavailable: {e}") from e


def render(result: dict) -> str:
    """Tool result as text for the LLM, capped in length."""
    s = json.dumps(result, ensure_ascii=False, default=str)
    if len(s) > config.TOOL_OUTPUT_CHARS:
        s = s[: config.TOOL_OUTPUT_CHARS] + '..."(truncated)"'
    return s

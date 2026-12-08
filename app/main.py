"""BoxBox API + chat UI.

    uvicorn app.main:app --port 7860
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from boxbox import __version__, config, reports
from boxbox.agent import Agent
from boxbox.llm import LLMError, make_llm
from boxbox.tools import Tools

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="BoxBox - F1 race strategy assistant", version=__version__)

_docs = {d["id"]: d for d in reports.load()}
_latest = max(_docs.values(), key=lambda d: d["date"])
_tools = Tools()
_agent: Agent | None = None
_llm_error: str | None = None
try:
    _agent = Agent(make_llm(), _tools, data_through=_latest["title"])
except LLMError as e:          # app still serves the UI and explains what's missing
    _llm_error = str(e)

EXAMPLES = [
    "Who has won the most races in 2026, and how dominant has it been?",
    "Who is favourite to win the next race, and why?",
    "What happened at the 2021 Abu Dhabi Grand Prix?",
    "Which drivers have won the Monaco Grand Prix from outside the top 3 on the grid?",
    "How did safety cars affect the 2026 season? Which races had the most?",
    "What were the fastest pit stops of 2025?",
]

# ------------------------------------------------------------ observability
_stats = {"questions": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0}
_tool_use: Counter = Counter()
_latency: deque = deque(maxlen=500)

# Simple per-visitor rate limit: protects the API key's free credits.
RATE_LIMIT, RATE_WINDOW_S = 12, 600
_hits: dict[str, deque] = defaultdict(deque)


def _rate_limited(ip: str) -> bool:
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > RATE_WINDOW_S:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    return False


class Turn(BaseModel):
    role: str
    content: str


class Ask(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=12)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "llm_ready": _agent is not None,
            "model": config.LLM_MODEL, "data_through": _latest["title"],
            "prediction_service": bool(config.PITWALL_URL)}


@app.get("/metrics")
def metrics():
    lat = sorted(_latency)
    pick = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))]) if lat else None
    return {**_stats, "tool_calls": dict(_tool_use), "latency_ms_p50": pick(0.5),
            "latency_ms_p95": pick(0.95)}


@app.get("/api/examples")
def examples():
    return {"examples": EXAMPLES, "data_through": _latest["title"],
            "llm_ready": _agent is not None, "llm_error": _llm_error}


@app.get("/api/report/{report_id}")
def report(report_id: str):
    d = _docs.get(report_id)
    if not d:
        raise HTTPException(404, "No such report")
    return d


@app.post("/api/ask")
def ask(body: Ask, request: Request):
    if _agent is None:
        raise HTTPException(503, _llm_error or "The language model is not configured.")
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?")
    if _rate_limited(ip.split(",")[0].strip()):
        raise HTTPException(429, "Too many questions in a short time. Try again in a few minutes.")
    try:
        result = _agent.run(body.question, [t.model_dump() for t in body.history])
    except LLMError as e:
        _stats["errors"] += 1
        raise HTTPException(502, str(e))
    _stats["questions"] += 1
    _stats["prompt_tokens"] += result.prompt_tokens
    _stats["completion_tokens"] += result.completion_tokens
    _latency.append(result.latency_ms)
    _tool_use.update(s.name for s in result.steps if s.kind == "tool")
    return result.to_dict()


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")

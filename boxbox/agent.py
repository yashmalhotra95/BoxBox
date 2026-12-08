"""The agent loop: the LLM decides which tool to call, sees the result, and
repeats until it can answer. Every step is recorded in a trace so the UI can
show exactly how an answer was produced."""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import dataclass, field

from . import config
from .llm import LLMError, LLMReply
from .tools import TOOL_SPECS, ToolError, Tools, render

SYSTEM_PROMPT = """You are BoxBox, a Formula 1 race strategy assistant. Today is {today}. \
Your data covers every Grand Prix from 1950 up to the {data_through}.

How to work:
- Use run_sql for exact facts: winners, counts, points, standings, grid and finishing positions, \
pit-stop times. Prefer the v_* views. Check spellings with a LIKE query if a filter returns nothing.
- Use search_race_reports to explain what happened in a race or to find a race from a description.
- Use predict_race for questions about who will or might win.
- You may call several tools, one after another. Do not guess numbers: if the tools do not \
contain the answer, say so plainly and suggest what you can answer instead.
- General F1 knowledge (how an undercut works, what a safety car does) may come from you, but \
say it is general knowledge rather than from the data.

How to answer:
- Lead with the answer in one or two sentences, then the supporting detail. Keep it under 200 words.
- Cite sources inline: [R<id>] for a race report (for example [R1190]), [SQL] for a database \
query result, [PRED] for the prediction model. Every number must have a citation.
- For predictions, give probabilities as percentages and note they come from a model, not a certainty."""


@dataclass
class Step:
    kind: str            # "tool" or "answer"
    name: str = ""
    arguments: dict = field(default_factory=dict)
    output: str = ""
    error: str | None = None
    ms: float = 0.0


@dataclass
class AgentResult:
    answer: str
    steps: list[Step]
    sources: list[dict]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    stopped_early: bool = False

    def to_dict(self) -> dict:
        return {"answer": self.answer, "steps": [s.__dict__ for s in self.steps],
                "sources": self.sources, "usage": {"prompt_tokens": self.prompt_tokens,
                                                   "completion_tokens": self.completion_tokens},
                "latency_ms": round(self.latency_ms), "model": self.model,
                "stopped_early": self.stopped_early}


class Agent:
    def __init__(self, llm, tools: Tools, data_through: str, max_steps: int = config.MAX_STEPS):
        self.llm, self.tools, self.max_steps = llm, tools, max_steps
        self.data_through = data_through

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(today=dt.date.today().strftime("%d %B %Y"),
                                    data_through=self.data_through)

    def run(self, question: str, history: list[dict] | None = None) -> AgentResult:
        t0 = time.perf_counter()
        messages = [{"role": "system", "content": self.system_prompt()}]
        for turn in (history or [])[-6:]:          # short memory of the conversation
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])[:2000]})
        messages.append({"role": "user", "content": question})

        steps: list[Step] = []
        sources: dict[str, dict] = {}
        p_tok = c_tok = 0
        answer, stopped = "", False

        for i in range(self.max_steps + 1):
            final_turn = i == self.max_steps
            reply: LLMReply = self.llm.chat(messages, tools=None if final_turn else TOOL_SPECS)
            p_tok += reply.prompt_tokens
            c_tok += reply.completion_tokens
            if not reply.tool_calls:
                answer = reply.content.strip()
                stopped = final_turn
                break

            messages.append({"role": "assistant", "content": reply.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.name,
                                                          "arguments": json.dumps(c.arguments)}}
                                            for c in reply.tool_calls]})
            for call in reply.tool_calls:
                s = Step("tool", call.name, call.arguments)
                ts = time.perf_counter()
                try:
                    result = self.tools.call(call.name, call.arguments)
                    s.output = render(result)
                    self._collect_sources(call.name, call.arguments, result, sources)
                except (ToolError, TypeError) as e:
                    s.error = str(e)
                    s.output = json.dumps({"error": str(e)})
                s.ms = round((time.perf_counter() - ts) * 1000, 1)
                steps.append(s)
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                 "content": s.output})
            if i == self.max_steps - 1:
                messages.append({"role": "user", "content":
                                 "Tool budget used up. Answer now with what you have, "
                                 "and say what you could not find."})

        steps.append(Step("answer", output=answer))
        cited = set(re.findall(r"\[(R\d+|SQL|PRED)\]", answer))
        src = [v | {"cited": k in cited} for k, v in sources.items()]
        return AgentResult(answer, steps, src, p_tok, c_tok,
                           (time.perf_counter() - t0) * 1000, getattr(self.llm, "model", ""), stopped)

    @staticmethod
    def _collect_sources(name, args, result, sources):
        if name == "search_race_reports":
            for r in result.get("reports", []):
                sources[r["id"]] = {"id": r["id"], "type": "report", "title": r["title"],
                                    "text": r["text"]}
        elif name == "run_sql":
            q = sources.setdefault("SQL", {"id": "SQL", "type": "sql", "title": "Database queries",
                                           "queries": []})
            q["queries"].append({"query": args.get("query"), "columns": result["columns"],
                                 "rows": result["rows"][:10], "row_count": result["row_count"]})
        elif name == "predict_race":
            sources["PRED"] = {"id": "PRED", "type": "prediction",
                               "title": f"PitWall prediction: {result['race']}", "data": result}


def make_agent(llm=None, tools: Tools | None = None) -> Agent:
    from . import reports
    from .llm import make_llm
    docs = reports.load()
    latest = max(docs, key=lambda d: d["date"])
    return Agent(llm or make_llm(), tools or Tools(), data_through=latest["title"])


__all__ = ["Agent", "AgentResult", "LLMError", "make_agent"]

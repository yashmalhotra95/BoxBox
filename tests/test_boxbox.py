import pytest
from fastapi.testclient import TestClient

from boxbox import database as db
from boxbox.agent import Agent
from boxbox.llm import LLMReply, ScriptedLLM, ToolCall, _inline_tool_calls
from boxbox.retrieval import Retriever
from boxbox.tools import ToolError, Tools


@pytest.fixture(scope="module")
def retriever():
    return Retriever.load()


# ----------------------------------------------------------- SQL guardrails
@pytest.mark.parametrize("sql", [
    "DELETE FROM results",
    "DROP TABLE results",
    "SELECT 1; DROP TABLE results",
    "PRAGMA table_info(results)",
    "ATTACH DATABASE 'x.db' AS x",
    "WITH x AS (SELECT 1) INSERT INTO status VALUES (999, 'x')",
])
def test_writes_are_blocked(sql):
    with pytest.raises(db.SQLError):
        db.run_query(sql)


def test_select_works_and_is_capped():
    r = db.run_query("SELECT driver FROM v_results")
    assert r["row_count"] == 50 and r["truncated"]


def test_slow_query_times_out():
    with pytest.raises(db.SQLError, match="longer than"):
        db.run_query("SELECT COUNT(*) FROM results a, results b, results c", timeout_s=0.5)


def test_views_answer_a_known_fact():
    r = db.run_query("SELECT driver FROM v_results WHERE year=2021 "
                     "AND race='Abu Dhabi Grand Prix' AND won=1")
    assert r["rows"] == [["Max Verstappen"]]


# --------------------------------------------------------------- retrieval
def test_named_race_is_found_first(retriever):
    hits = retriever.search("What happened at the 2021 Abu Dhabi Grand Prix?")
    assert hits[0].doc["title"] == "2021 Abu Dhabi Grand Prix"


def test_accents_do_not_matter(retriever):
    assert retriever.detect("Hulkenberg at Sao Paulo")["drivers"] == ["hulkenberg"]


# -------------------------------------------------------------- agent loop
def _tools():
    pages = {
        "/api/races": [{"raceId": 1, "year": 2026, "name": "Abu Dhabi Grand Prix", "circuit": "Yas Marina",
                        "country": "UAE", "date": "2026-12-06", "completed": False}],
        "/api/predict/1": {"mode": "pre", "source": "test", "actual_winner": None,
                           "entries": [{"name": "A Driver", "team": "T", "grid": None,
                                        "win_probability": 0.4}]},
    }
    return Tools(pitwall_url="http://pitwall", http_get=lambda u: pages[u.replace("http://pitwall", "")])


def test_agent_uses_tools_then_answers():
    llm = ScriptedLLM([
        LLMReply("", [ToolCall("1", "run_sql", {"query": "SELECT COUNT(*) FROM races"})]),
        LLMReply("", [ToolCall("2", "predict_race", {"race": "Abu Dhabi"})]),
        LLMReply("There are many races [SQL]; A Driver is favourite at 40% [PRED]."),
    ])
    res = Agent(llm, _tools(), "test").run("q")
    assert [s.name for s in res.steps if s.kind == "tool"] == ["run_sql", "predict_race"]
    assert {s["id"] for s in res.sources if s["cited"]} == {"SQL", "PRED"}
    # the tool result was fed back to the model
    assert any(m["role"] == "tool" for m in llm.seen[1])


def test_tool_errors_are_returned_to_the_model_not_raised():
    llm = ScriptedLLM([
        LLMReply("", [ToolCall("1", "run_sql", {"query": "DROP TABLE races"})]),
        LLMReply("I couldn't run that."),
    ])
    res = Agent(llm, _tools(), "test").run("q")
    assert res.steps[0].error and "SELECT" in res.steps[0].error
    assert "error" in llm.seen[1][-1]["content"]


def test_step_budget_forces_an_answer():
    loop = [LLMReply("", [ToolCall(str(i), "run_sql", {"query": "SELECT 1"})]) for i in range(10)]
    llm = ScriptedLLM(loop[:3] + [LLMReply("Out of budget answer.")])
    res = Agent(llm, _tools(), "test", max_steps=3).run("q")
    assert res.answer == "Out of budget answer."
    assert sum(s.kind == "tool" for s in res.steps) == 3


def test_unknown_tool_is_an_error():
    with pytest.raises(ToolError):
        _tools().call("format_disk", {})


def test_inline_tool_calls_are_recovered():
    calls = _inline_tool_calls('<tool_call>{"name": "run_sql", "arguments": {"query": "SELECT 1"}}</tool_call>')
    assert calls[0].name == "run_sql" and calls[0].arguments == {"query": "SELECT 1"}


# ------------------------------------------------------------------- API
def test_api_with_scripted_agent(monkeypatch):
    import app.main as m
    llm = ScriptedLLM([LLMReply("", [ToolCall("1", "search_race_reports", {"query": "2021 Abu Dhabi"})]),
                       LLMReply("Verstappen won [R1073].")])
    monkeypatch.setattr(m, "_agent", Agent(llm, Tools(), "test"))
    c = TestClient(m.app)
    r = c.post("/api/ask", json={"question": "Who won Abu Dhabi 2021?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("Verstappen")
    assert any(s["id"] == "R1073" and s["cited"] for s in body["sources"])
    assert c.get("/metrics").json()["questions"] >= 1
    assert c.post("/api/ask", json={"question": "x" * 600}).status_code == 422

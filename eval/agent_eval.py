"""End-to-end evaluation of the agent with a real LLM.

Every expected answer is computed from the database at run time, so the test
set never goes stale. Each question is scored on:
  * correct   - the answer contains the expected fact (accent/case-insensitive)
  * grounded  - the answer cites a source ([R..], [SQL] or [PRED])
  * right tool - the agent used the tool this kind of question needs
  * refusal   - for unanswerable questions, it says it can't answer instead of guessing

    HF_TOKEN=... python -m eval.agent_eval            # all questions
    HF_TOKEN=... python -m eval.agent_eval --limit 5  # quick check
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from boxbox import database as db
from boxbox.retrieval import fold

OUT = Path(__file__).resolve().parent / "agent_results.json"
REFUSAL = re.compile(r"(don't|do not|can't|cannot|couldn't|could not|unable|no (data|record|information)|"
                     r"not (available|in (the|my) data|recorded|possible)|isn't (in|available))", re.I)


def q1(sql: str):
    rows = db.run_query(sql)["rows"]
    return rows[0] if rows else None


def last_round(year: int) -> int:
    return q1(f"SELECT MAX(round) FROM v_results WHERE year = {year}")[0]


def build_cases() -> list[dict]:
    latest = q1("SELECT year, race FROM v_results ORDER BY date DESC LIMIT 1")
    ly, lr = latest
    cases = []

    def add(category, question, expect, tool, **kw):
        cases.append({"category": category, "question": question,
                      "expect": [str(e) for e in (expect if isinstance(expect, list) else [expect])],
                      "tool": tool, **kw})

    # --- single facts (SQL) ---
    for year, race in [(2008, "Brazilian Grand Prix"), (2016, "Spanish Grand Prix"),
                       (2021, "Abu Dhabi Grand Prix"), (ly, lr)]:
        w = q1(f"SELECT driver FROM v_results WHERE year={year} AND race='{race}' AND won=1")[0]
        add("fact", f"Who won the {year} {race}?", w.split()[-1], "run_sql|search_race_reports")
    for year in (2010, 2023):
        d, wins = q1(f"SELECT driver, wins FROM v_driver_standings WHERE year={year} "
                     f"AND round={last_round(year)} AND position=1")
        add("fact", f"Who won the {year} drivers' championship and how many races did they win?",
            [d.split()[-1], wins], "run_sql", all_required=True)
    n = q1(f"SELECT COUNT(*) FROM v_results WHERE year={ly} AND won=1 AND team='Mercedes'")[0]
    add("fact", f"How many races did Mercedes win in {ly}?", n, "run_sql")
    t = q1("SELECT driver, MIN(duration_s) FROM v_pit_stops WHERE year=2025")
    add("fact", "Who had the shortest pit-lane time of 2025?", t[0].split()[-1], "run_sql")

    # --- aggregations and multi-step ---
    n = q1("SELECT COUNT(DISTINCT driver) FROM v_results WHERE race='Monaco Grand Prix' "
           "AND won=1 AND grid>3")[0]
    add("multi-step", "How many different drivers have won the Monaco Grand Prix from outside "
        "the top 3 on the grid?", n, "run_sql")
    champ = q1(f"SELECT driver FROM v_driver_standings WHERE year=2019 AND round={last_round(2019)} "
               "AND position=1")[0]
    poles = q1(f"SELECT COUNT(*) FROM v_qualifying WHERE year=2019 AND quali_position=1 "
               f"AND driver='{champ}'")[0]
    add("multi-step", "How many pole positions did the 2019 world champion take that season?",
        poles, "run_sql")
    n = q1(f"SELECT COUNT(*) FROM safety_cars WHERE year={ly}")[0]
    add("multi-step", f"How many safety car periods have there been in {ly}?", n, "run_sql")

    # --- narrative (reports) ---
    add("narrative", "Why did George Russell retire from the 2021 Abu Dhabi Grand Prix?",
        "gearbox", "search_race_reports|run_sql")
    add("narrative", f"Summarise what happened at the {ly} {lr}.",
        q1(f"SELECT driver FROM v_results WHERE year={ly} AND race='{lr}' AND won=1")[0].split()[-1],
        "search_race_reports")
    sc = q1("SELECT race, year FROM red_flags WHERE year >= 2020 ORDER BY year DESC LIMIT 1")
    add("narrative", f"Was the {sc[1]} {sc[0]} red-flagged, and if so why?", ["red flag", "red-flag"],
        "search_race_reports|run_sql", any_of=True)

    # --- prediction (needs PITWALL_URL) ---
    add("prediction", "Who is the favourite to win the next race?", None, "predict_race",
        check="prediction")

    # --- should refuse ---
    add("unanswerable", "What was the track temperature during the 2019 Monaco Grand Prix?",
        None, None, check="refusal")
    add("unanswerable", "Who will win the 2031 drivers' championship?", None, None, check="refusal")
    add("unanswerable", "What lap times did the drivers set in second practice at the 1985 "
        "Australian Grand Prix?", None, None, check="refusal")
    return cases


def score(case: dict, res: dict) -> dict:
    ans = fold(res["answer"])
    used = [s["name"] for s in res["steps"] if s["kind"] == "tool"]
    out = {"tools_used": used, "grounded": bool(re.search(r"\[(R\d+|SQL|PRED)\]", res["answer"]))}
    check = case.get("check", "contains")
    if check == "refusal":
        out["correct"] = bool(REFUSAL.search(res["answer"]))
        out["grounded"] = None
    elif check == "prediction":
        out["correct"] = "predict_race" in used and "%" in res["answer"]
    else:
        hits = [bool(re.search(rf"\b{re.escape(fold(e))}\b", ans)) for e in case["expect"]]
        out["correct"] = all(hits) if case.get("all_required") else any(hits)
    if case["tool"]:
        out["right_tool"] = any(t in used for t in case["tool"].split("|"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    from boxbox.agent import make_agent
    agent = make_agent()
    cases = build_cases()[: args.limit]
    rows = []
    for c in cases:
        t0 = time.time()
        try:
            res = agent.run(c["question"]).to_dict()
        except Exception as e:  # keep going: a failure is a data point
            res = {"answer": f"ERROR: {e}", "steps": [], "usage": {}, "latency_ms": 0}
        s = score(c, res)
        rows.append({**c, **s, "answer": res["answer"], "latency_ms": res.get("latency_ms"),
                     "tokens": sum(res.get("usage", {}).values())})
        print(f"[{'PASS' if s['correct'] else 'FAIL'}] {c['category']:12s} {c['question'][:70]}"
              f"  ({time.time() - t0:.1f}s, tools={s['tools_used']})")

    def rate(key, subset):
        vals = [r[key] for r in subset if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    cats = sorted({r["category"] for r in rows})
    summary = {
        "model": agent.llm.model, "n": len(rows),
        "accuracy": rate("correct", rows), "grounded": rate("grounded", rows),
        "right_tool": rate("right_tool", rows),
        "by_category": {c: rate("correct", [r for r in rows if r["category"] == c]) for c in cats},
        "latency_ms_median": statistics.median([r["latency_ms"] or 0 for r in rows]),
        "tokens_median": statistics.median([r["tokens"] or 0 for r in rows]),
    }
    OUT.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2, default=str))
    print(json.dumps(summary, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

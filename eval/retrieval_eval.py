"""Measure the retriever on questions with a known correct race report.

Questions are generated from the data with several phrasings, from easy
("What happened at the 2019 Italian Grand Prix?") to hard (no race name at all,
only what happened in it). Reports recall@1, recall@5 and MRR for each
retrieval method, with and without metadata filters.

    python -m eval.retrieval_eval
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from boxbox import reports
from boxbox.retrieval import Retriever

OUT = Path(__file__).resolve().parent / "retrieval_results.json"


def make_questions(docs: list[dict], n: int = 400, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    pool = [d for d in docs if d["year"] >= 2000]
    qs = []
    for d in rng.sample(pool, n):
        winner = d["text"].split(") won")[0].split(". ")[-1].split(" (")[0]
        templates = [
            ("named race", f"What happened at the {d['year']} {d['race']}?"),
            ("circuit + year", f"Who retired from the {d['year']} race at {d['circuit']}?"),
            ("city + year", f"How did the {d['year']} race in {d['location']} unfold?"),
            ("winner + country", f"Tell me about {winner}'s win in {d['country']} in {d['year']}."),
            ("no year", f"Summarise a race {winner} won at {d['circuit']}."),
        ]
        # Harder: no race, circuit or place named - only what happened.
        text = d["text"]
        m = re.search(r"Did not finish: ([^(;]+) \(([^,]+), lap (\d+)\)", text)
        if m and int(m.group(3)) > 0:
            templates.append(("content only: retirement",
                              f"In {d['year']}, {m.group(1)} retired with {m.group(2)} on lap "
                              f"{m.group(3)}. Which race was that?"))
        m = re.search(r"Biggest climbers: ([^;.]+?) from (\d+\w\w) to (\d+\w\w)", text)
        if m:
            templates.append(("content only: climber",
                              f"Which race saw {m.group(1)} climb from {m.group(2)} to "
                              f"{m.group(3)} in {d['year']}?"))
        m = re.search(r"\. ([^.]+?) \([^)]+\) finished second and ([^.]+?) \([^)]+\) third", text)
        if m:
            templates.append(("content only: podium",
                              f"Which {d['year']} race did {winner} win ahead of {m.group(1)} "
                              f"and {m.group(2)}?"))
        kind, q = rng.choice(templates)
        # Some questions have more than one correct report (a driver can win at
        # the same circuit in several years); accept any of them.
        if kind == "no year":
            accept = [x["id"] for x in docs if x["circuit"] == d["circuit"]
                      and f"{winner} (" in x["text"].split(" won")[0]]
        elif kind == "content only: podium":
            head = text.split(" took pole")[0].split(" finished second")[0].split(". ", 1)[1]
            accept = [x["id"] for x in docs if x["year"] == d["year"] and head in x["text"]
                      and f"{m.group(2)} (" in x["text"].split(" third")[0]]
        else:
            accept = []
        qs.append({"question": q, "kind": kind, "answer_id": d["id"],
                   "accept": accept or [d["id"]]})
    return qs


def evaluate(ret: Retriever, qs: list[dict], method: str, use_filters: bool) -> dict:
    r1 = r5 = mrr = 0.0
    by_kind: dict[str, list[float]] = {}
    for q in qs:
        hits = ret.search(q["question"], k=10, method=method, use_filters=use_filters)
        ids = [h.doc["id"] for h in hits]
        rank = next((i + 1 for i, x in enumerate(ids) if x in q["accept"]), None)
        r1 += rank == 1
        r5 += bool(rank and rank <= 5)
        mrr += 1 / rank if rank else 0
        by_kind.setdefault(q["kind"], []).append(1.0 if rank and rank <= 5 else 0.0)
    n = len(qs)
    return {"recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3), "mrr": round(mrr / n, 3),
            "recall@5_by_kind": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_kind.items())}}


def main():
    docs = reports.load()
    ret = Retriever.load()
    qs = make_questions(docs)
    results = {}
    for method in ("bm25", "dense", "hybrid"):
        for filt in (False, True):
            name = f"{method}{' + metadata filters' if filt else ''}"
            results[name] = evaluate(ret, qs, method, filt)
            r = results[name]
            print(f"{name:28s} R@1={r['recall@1']:.3f} R@5={r['recall@5']:.3f} MRR={r['mrr']:.3f}"
                  f"  {r['recall@5_by_kind']}")
    OUT.write_text(json.dumps({"n_questions": len(qs), "results": results,
                               "examples": qs[:10]}, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

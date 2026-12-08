---
title: BoxBox F1 Race Strategy Assistant
emoji: 🏎️
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: F1 assistant that answers with SQL, race reports and an ML model
---

# BoxBox: an F1 race strategy assistant

BoxBox answers questions about Formula 1 by looking things up first. An open-source LLM decides which tools to use: it writes SQL against every race since 1950, searches written race reports, and calls the [PitWall](https://huggingface.co/spaces/<your-username>/pitwall) prediction model for upcoming races. Every number in an answer is cited, and the app shows each query and document behind it.

**Live demo:** `https://huggingface.co/spaces/<your-username>/boxbox` · **API docs:** `/docs`

![BoxBox screenshot](docs/screenshot.png)
*Interface preview. The answer text in this screenshot was scripted for the image; the tool calls and data beside it are real.*

## Architecture

```
                         ┌──────────────── agent loop (max 6 steps) ───────────────┐
 question ─► FastAPI ─►  │ open LLM (Hugging Face Inference Providers, tool calls)  │ ─► answer + citations
                         │   │ run_sql             │ search_race_reports │ predict_race
                         └───┼─────────────────────┼─────────────────────┼──────────┘
                             ▼                     ▼                     ▼
                     SQLite (read-only)     hybrid retriever       PitWall API (Project 1)
                     13 tables + 7 views    BM25 + LSA + filters   win probabilities
                     1950 → latest race     1,171 race reports
```

| Part | What it does | Where |
|---|---|---|
| **Data build** | Loads the Ergast/Jolpica F1 tables into SQLite and adds readable views (`v_results`, `v_qualifying`, ...) so the LLM writes simpler, more correct SQL. | `boxbox/database.py` |
| **Race reports** | Generates a factual write-up of every Grand Prix from the data: pole, podium, retirements and causes, biggest climbers, pit strategy, safety cars, red flags, title situation. These are the RAG corpus. | `boxbox/reports.py` |
| **Hybrid retrieval** | BM25 for exact names, LSA vectors (TF-IDF + truncated SVD) for related wording, fused with reciprocal rank fusion; years, races, circuits and drivers in the query narrow the search. | `boxbox/retrieval.py` |
| **Tools** | `run_sql`, `search_race_reports`, `predict_race` with JSON schemas the LLM sees. | `boxbox/tools.py` |
| **Agent** | Tool-calling loop with a step budget, error feedback to the model, conversation memory, source tracking and citation checks. | `boxbox/agent.py` |
| **LLM client** | Hugging Face `InferenceClient`; recovers tool calls that some open models write as text. A scripted client makes the loop testable offline. | `boxbox/llm.py` |
| **API + UI** | `/api/ask`, `/metrics`, per-visitor rate limiting, and a chat page that shows every step. | `app/` |

## Guardrails

The LLM writes SQL, so the database is protected in layers (`boxbox/database.py`, tested in `tests/`):

1. The file is opened **read-only**.
2. A SQLite **authorizer** rejects anything other than reading, including writes hidden inside `WITH` clauses, `ATTACH` and `PRAGMA`.
3. **One statement** at a time, **3-second** time limit, **50-row** cap.
4. Tool errors go back to the model as messages, so it can correct its own query instead of the request failing.

The system prompt requires a citation for every number and tells the model to say when the data doesn't contain an answer.

## Evaluation

### Retrieval (runs offline)

400 questions generated from the data, from easy ("What happened at the 2019 Italian Grand Prix?") to hard, with no race or place named ("In 2014, X retired with a gearbox failure on lap 31. Which race was that?"). `python -m eval.retrieval_eval`

| Method | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| BM25 | 0.83 | 0.97 | 0.89 |
| Dense (LSA) | 0.72 | 0.95 | 0.81 |
| Dense + metadata filters | 0.73 | 0.96 | 0.83 |
| Hybrid (RRF) | 0.78 | **0.98** | 0.86 |
| **Hybrid + metadata filters (used)** | 0.80 | 0.97 | 0.87 |

What I learned: because the reports are full of names, plain BM25 is the best at putting the right report *first*. The agent reads the top 4, though, and there hybrid search finds the right report most often. Weighting BM25 higher in the fusion didn't help on a separate tuning set, so the fusion stays equal-weighted.

### Agent, end to end (needs a Hugging Face token)

`python -m eval.agent_eval` asks 18 questions in five groups (single facts, multi-step, race narratives, predictions, and questions it **should refuse**, such as track temperature, which isn't in the data). Expected answers are computed from the database at run time, so the test never goes stale. It scores correctness, whether the answer is cited, whether the right tool was used, latency and tokens.

| Model | Accuracy | Cited | Right tool | Median latency |
|---|---|---|---|---|
| *Run `python -m eval.agent_eval` and paste the summary here* | | | | |

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m boxbox.build                 # database, reports, search index (~15 s)
pytest -q                              # guardrails, retrieval, agent loop, API

export HF_TOKEN=hf_...                 # Windows: set HF_TOKEN=hf_...
export PITWALL_URL=https://<your-username>-pitwall.hf.space   # optional
python scripts/check_model.py          # confirms the model supports tool calling
uvicorn app.main:app --port 7860       # open http://localhost:7860
```

Settings (environment variables): `HF_TOKEN` (required for answers), `LLM_MODEL` (default `Qwen/Qwen2.5-72B-Instruct`), `PITWALL_URL` (enables predictions), `MAX_STEPS` (default 6).

To use any OpenAI-compatible provider instead of Hugging Face (for example Groq, which has a free tier), set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`:

```bash
export LLM_BASE_URL=https://api.groq.com/openai/v1
export LLM_API_KEY=gsk_...
export LLM_MODEL=openai/gpt-oss-120b
```

## Deploy to Hugging Face Spaces

Create a Space with the **Docker** SDK and push this repo to it. In the Space settings add `HF_TOKEN` as a **secret** and `PITWALL_URL` as a **variable**. The image builds the database and search index while it is being built.

## Tech

Python, SQL (SQLite), pandas, NumPy, scikit-learn (BM25, LSA), Hugging Face Inference, LLM tool calling, RAG, FastAPI, HTML/JavaScript, Docker, GitHub Actions.

## Limits

- Data covers results, qualifying, standings, pit stops, safety cars and red flags. It has no weather, tyre compounds, team radio or lap-by-lap telemetry, so BoxBox should say it can't answer those.
- Answer quality depends on the open model; `eval/agent_eval.py` is how to compare models.
- Race reports are generated from tables, so they describe *what* happened, not the commentary of *why*.

Data: [Ergast/Jolpica](https://github.com/jolpica/jolpica-f1) via [TracingInsights/RaceData](https://github.com/TracingInsights/RaceData), CC0. Independent project, not associated with Formula 1 or the FIA. F1 and related marks are trademarks of Formula One Licensing B.V.

"""Settings, read from environment variables so nothing secret lives in code."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
ART_DIR = Path(os.getenv("BOXBOX_ARTIFACTS", ROOT / "artifacts"))
DB_PATH = ART_DIR / "f1.db"
REPORTS_PATH = ART_DIR / "reports.jsonl"
INDEX_PATH = ART_DIR / "index.joblib"

# LLM served through Hugging Face Inference Providers.
HF_TOKEN = os.getenv("HF_TOKEN")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-72B-Instruct")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

# Optional: any OpenAI-compatible provider instead of Hugging Face, e.g. Groq
#   LLM_BASE_URL=https://api.groq.com/openai/v1  LLM_API_KEY=gsk_...  LLM_MODEL=openai/gpt-oss-120b
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY")

# Agent limits.
MAX_STEPS = int(os.getenv("MAX_STEPS", "6"))
MAX_SQL_ROWS = 50
SQL_TIMEOUT_S = 3.0
TOOL_OUTPUT_CHARS = 6000

# The PitWall prediction service (Project 1), called as a tool.
PITWALL_URL = os.getenv("PITWALL_URL", "").rstrip("/")

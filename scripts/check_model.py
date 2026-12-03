"""Check that the chosen LLM is live on Hugging Face with tool calling, and list
alternatives if it isn't.

    python scripts/check_model.py                       # checks LLM_MODEL
    python scripts/check_model.py Qwen/Qwen3-32B         # checks another model
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

ROUTER = "https://router.huggingface.co/v1/models"


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "boxbox"}), timeout=30) as r:
        return json.loads(r.read())


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else os.getenv("LLM_MODEL", "Qwen/Qwen2.5-72B-Instruct")
    data = get(ROUTER)["data"]
    by_id = {m["id"]: m for m in data}
    m = by_id.get(model)
    ok = [p for p in (m or {}).get("providers", []) if p.get("supports_tools") and p.get("status") == "live"]
    if ok:
        print(f"OK: {model} supports tool calling on: {', '.join(p['provider'] for p in ok)}")
        return 0
    print(f"{model} is not live with tool calling right now. Models that are:")
    for mid, info in sorted(by_id.items()):
        if any(p.get("supports_tools") and p.get("status") == "live" for p in info.get("providers", [])):
            print("  ", mid)
    print("Set LLM_MODEL to one of these (as a Space variable or environment variable).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

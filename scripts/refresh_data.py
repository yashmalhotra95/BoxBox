"""Download the latest F1 tables (Ergast/Jolpica format, CC0) into data/raw/.

    python scripts/refresh_data.py && python -m boxbox.build

Source: https://github.com/TracingInsights/RaceData (auto-updated from the
Jolpica F1 API after every race weekend).
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/TracingInsights/RaceData/main/data/{}.csv"
RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
TABLES = ["races", "results", "qualifying", "driver_standings", "constructor_standings",
          "sprint_results", "drivers", "constructors", "circuits", "status", "pit_stops",
          "safety_cars", "red_flags"]


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        url = BASE.format(name)
        with urllib.request.urlopen(url, timeout=60) as resp:
            body = resp.read()
        if not body.startswith(b"\xef\xbb\xbf") and b"," not in body[:200]:
            print(f"Unexpected content for {name}; aborting", file=sys.stderr)
            return 1
        tmp = RAW / f"{name}.csv.tmp"
        tmp.write_bytes(body)
        tmp.replace(RAW / f"{name}.csv")
        print(f"  {name:24s} {len(body) / 1024:8.0f} KB")
    print("Data refreshed. Now run: python -m boxbox.build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build everything the app needs from data/raw: database, reports, search index.

    python -m boxbox.build
"""
from __future__ import annotations

import time

from . import config, database, reports
from .retrieval import Retriever


def main():
    t0 = time.time()
    config.ART_DIR.mkdir(parents=True, exist_ok=True)
    print("Building SQLite database ...")
    database.build()
    print("Writing race reports ...")
    docs = reports.build()
    print(f"  {len(docs)} reports")
    print("Building hybrid search index ...")
    Retriever(docs).save()
    print(f"Done in {time.time() - t0:.0f}s -> {config.ART_DIR}")


if __name__ == "__main__":
    main()

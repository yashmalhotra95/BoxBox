"""Build the SQLite database and run read-only queries against it safely.

The raw Ergast tables use numeric ids everywhere, which makes them hard for an
LLM to query correctly. So the build adds a few readable views (v_results,
v_qualifying, ...) and the agent is told to prefer those.
"""
from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import pandas as pd

from . import config

TABLES = ["races", "results", "qualifying", "driver_standings", "constructor_standings",
          "sprint_results", "drivers", "constructors", "circuits", "status", "pit_stops"]

VIEWS = {
    "v_races": """
        SELECT r.raceId AS race_id, r.year, r.round, r.name AS race, r.date,
               c.name AS circuit, c.location, c.country
        FROM races r JOIN circuits c USING (circuitId)""",
    "v_results": """
        SELECT r.raceId AS race_id, r.year, r.round, r.name AS race, r.date,
               c.name AS circuit, c.country,
               d.forename || ' ' || d.surname AS driver, d.code AS driver_code,
               k.name AS team, res.grid, res.positionOrder AS finish_position,
               res.positionText AS position_text, res.points, res.laps,
               s.status, res.fastestLapTime AS fastest_lap_time,
               CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END AS won
        FROM results res
        JOIN races r USING (raceId) JOIN circuits c USING (circuitId)
        JOIN drivers d USING (driverId) JOIN constructors k USING (constructorId)
        JOIN status s USING (statusId)""",
    "v_qualifying": """
        SELECT r.raceId AS race_id, r.year, r.round, r.name AS race,
               d.forename || ' ' || d.surname AS driver, d.code AS driver_code,
               k.name AS team, q.position AS quali_position, q.q1, q.q2, q.q3
        FROM qualifying q JOIN races r USING (raceId)
        JOIN drivers d USING (driverId) JOIN constructors k USING (constructorId)""",
    "v_sprint_results": """
        SELECT r.raceId AS race_id, r.year, r.round, r.name AS race,
               d.forename || ' ' || d.surname AS driver, k.name AS team,
               sr.grid, sr.positionOrder AS finish_position, sr.points
        FROM sprint_results sr JOIN races r USING (raceId)
        JOIN drivers d USING (driverId) JOIN constructors k USING (constructorId)""",
    "v_driver_standings": """
        SELECT r.raceId AS race_id, r.year, r.round, r.name AS after_race,
               d.forename || ' ' || d.surname AS driver, ds.position, ds.points, ds.wins
        FROM driver_standings ds JOIN races r USING (raceId) JOIN drivers d USING (driverId)""",
    "v_constructor_standings": """
        SELECT r.raceId AS race_id, r.year, r.round, r.name AS after_race,
               k.name AS team, cs.position, cs.points, cs.wins
        FROM constructor_standings cs JOIN races r USING (raceId)
        JOIN constructors k USING (constructorId)""",
    "v_pit_stops": """
        SELECT r.raceId AS race_id, r.year, r.round, r.name AS race,
               d.forename || ' ' || d.surname AS driver, p.stop, p.lap,
               p.milliseconds / 1000.0 AS duration_s
        FROM pit_stops p JOIN races r USING (raceId) JOIN drivers d USING (driverId)""",
}

# One-line descriptions handed to the LLM in the tool definition.
SCHEMA_DOC = """Views (prefer these):
- v_races(race_id, year, round, race, date, circuit, location, country)
- v_results(race_id, year, round, race, date, circuit, country, driver, driver_code, team, grid, finish_position, position_text, points, laps, status, fastest_lap_time, won)
- v_qualifying(race_id, year, round, race, driver, driver_code, team, quali_position, q1, q2, q3)
- v_sprint_results(race_id, year, round, race, driver, team, grid, finish_position, points)
- v_driver_standings(race_id, year, round, after_race, driver, position, points, wins)  -- standings AFTER that race
- v_constructor_standings(race_id, year, round, after_race, team, position, points, wins)
- v_pit_stops(race_id, year, round, race, driver, stop, lap, duration_s)  -- 2011 onward
- safety_cars(race_id, year, race, cause, deployed_lap, retreated_lap, full_laps)
- red_flags(race_id, year, race, lap, resumed, incident, excluded)
Notes: race names look like 'Monaco Grand Prix'; filter by year too. grid 0 = pit-lane start.
finish_position is the classified order (1 = winner). Team names: 'Red Bull', 'Mercedes', 'Ferrari', 'McLaren'.
Final season standings = the row for the last round of that year."""


def build(raw_dir: Path = config.RAW_DIR, db_path: Path = config.DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    races = pd.read_csv(raw_dir / "races.csv", na_values=["\\N"])
    for name in TABLES:
        df = pd.read_csv(raw_dir / f"{name}.csv", na_values=["\\N"])
        df.to_sql(name, con, index=False)

    # Safety cars and red flags are keyed by "YYYY Name"; map them to race ids.
    key = races.assign(key=races.year.astype(str) + " " + races.name).set_index("key")
    sc = pd.read_csv(raw_dir / "safety_cars.csv")
    sc = pd.DataFrame({
        "race_id": sc.Race.map(key.raceId), "year": sc.Race.str[:4].astype(int),
        "race": sc.Race.str[5:], "cause": sc.Cause, "deployed_lap": sc.Deployed,
        "retreated_lap": sc.Retreated, "full_laps": sc.FullLaps})
    sc.to_sql("safety_cars", con, index=False)
    rf = pd.read_csv(raw_dir / "red_flags.csv")
    rf = pd.DataFrame({
        "race_id": rf.Race.map(key.raceId), "year": rf.Race.str[:4].astype(int),
        "race": rf.Race.str[5:], "lap": rf.Lap, "resumed": rf.Resumed,
        "incident": rf.Incident, "excluded": rf.Excluded})
    rf.to_sql("red_flags", con, index=False)

    for name, sql in VIEWS.items():
        con.execute(f"CREATE VIEW {name} AS {sql}")
    for t, col in [("results", "raceId"), ("qualifying", "raceId"), ("pit_stops", "raceId"),
                   ("driver_standings", "raceId"), ("constructor_standings", "raceId")]:
        con.execute(f"CREATE INDEX idx_{t}_{col} ON {t}({col})")
    con.commit()
    con.close()


# ---------------------------------------------------------------- safe queries
class SQLError(Exception):
    pass


_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def run_query(sql: str, db_path: Path = config.DB_PATH, max_rows: int = config.MAX_SQL_ROWS,
              timeout_s: float = config.SQL_TIMEOUT_S) -> dict:
    """Run one read-only SELECT. Layers of protection:
    1. the database file is opened read-only,
    2. an authorizer denies anything other than reading,
    3. a single statement only,
    4. a time limit and a row limit.
    """
    sql = sql.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", sql, re.I):
        raise SQLError("Only SELECT queries are allowed.")
    if ";" in sql:
        raise SQLError("Send one statement at a time.")

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    try:
        con.set_authorizer(_authorizer)
        deadline = time.monotonic() + timeout_s
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        try:
            cur = con.execute(sql)
            rows = cur.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e):
                raise SQLError(f"Query took longer than {timeout_s:.0f}s; narrow it down.") from e
            raise SQLError(str(e)) from e
        except sqlite3.DatabaseError as e:
            if "not authorized" in str(e):
                raise SQLError("Not allowed: this database is read-only.") from e
            raise SQLError(str(e)) from e
        cols = [c[0] for c in cur.description or []]
    finally:
        con.close()
    truncated = len(rows) > max_rows
    return {"columns": cols, "rows": [list(r) for r in rows[:max_rows]],
            "row_count": min(len(rows), max_rows), "truncated": truncated}

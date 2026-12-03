"""Turn the database into one short written report per race.

These reports are the retrieval corpus: they carry the "story" of a race
(who started where, retirements, safety cars, pit strategy, title fight) that
is awkward to get from SQL alone. Each report is generated from the data, so
every sentence in it can be traced back to a table.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


NON_STARTERS = {"Did not qualify", "Did not prequalify", "Did not start", "Withdrew",
                "Excluded"}


def _ordinal(n: int) -> str:
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _read(raw: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(raw / f"{name}.csv", na_values=["\\N"])


def build(raw: Path = config.RAW_DIR, out: Path = config.REPORTS_PATH) -> list[dict]:
    races = _read(raw, "races")
    circuits = _read(raw, "circuits").set_index("circuitId")
    drivers = _read(raw, "drivers")
    drivers["name"] = drivers.forename + " " + drivers.surname
    dname = drivers.set_index("driverId").name
    teams = _read(raw, "constructors").set_index("constructorId").name
    status = _read(raw, "status").set_index("statusId").status
    results = _read(raw, "results")
    quali = _read(raw, "qualifying")
    sprint = _read(raw, "sprint_results")
    pits = _read(raw, "pit_stops")
    ds = _read(raw, "driver_standings")
    cs = _read(raw, "constructor_standings")
    sc = pd.read_csv(raw / "safety_cars.csv")
    rf = pd.read_csv(raw / "red_flags.csv")

    races["key"] = races.year.astype(str) + " " + races.name
    rounds_in_year = races.groupby("year")["round"].max()
    results["driver"] = results.driverId.map(dname)
    results["team"] = results.constructorId.map(teams)
    results["status"] = results.statusId.map(status)

    docs = []
    for _, race in races[races.raceId.isin(results.raceId)].iterrows():
        rid = race.raceId
        c = circuits.loc[race.circuitId]
        res = results[results.raceId == rid].sort_values("positionOrder")
        date = pd.Timestamp(race.date)
        title = f"{race.year} {race['name']}"
        lines = [f"{title}, round {race['round']} of {rounds_in_year[race.year]}, "
                 f"held at {c['name']} in {c.location}, {c.country} on {date:%d %B %Y}."]

        win = res.iloc[0]
        if pd.isna(win.grid):
            grid_note = ""
        elif win.grid == 1:
            grid_note = " from pole position"
        elif win.grid == 0:
            grid_note = " from the pit lane"
        else:
            grid_note = f" from {_ordinal(win.grid)} on the grid"
        lines.append(f"{win.driver} ({win.team}) won{grid_note}.")
        podium = res.iloc[1:3]
        if len(podium) == 2:
            lines.append(f"{podium.iloc[0].driver} ({podium.iloc[0].team}) finished second and "
                         f"{podium.iloc[1].driver} ({podium.iloc[1].team}) third.")

        q = quali[quali.raceId == rid]
        pole = q[q.position == 1]
        if len(pole):
            p = pole.iloc[0]
            t = p.q3 if isinstance(p.q3, str) else (p.q2 if isinstance(p.q2, str) else p.q1)
            lap = f" with a {t}" if isinstance(t, str) else ""
            lines.append(f"{dname[p.driverId]} ({teams[p.constructorId]}) took pole{lap}.")
        fl = res[res["rank"] == 1]
        if len(fl):
            lines.append(f"Fastest lap: {fl.iloc[0].driver}, {fl.iloc[0].fastestLapTime}.")

        s = sprint[sprint.raceId == rid].sort_values("positionOrder")
        if len(s):
            lines.append(f"Sprint race winner: {dname[s.iloc[0].driverId]}.")

        starters = res[~res.status.isin(NON_STARTERS)]
        finishers = starters[starters.status.isin(["Finished", "Lapped"])
                             | starters.status.str.match(r"^\+\d+ Laps?$")]
        lines.append(f"{len(finishers)} of {len(starters)} starters were classified as finishers.")
        dnf = starters[~starters.index.isin(finishers.index)]
        if len(dnf):
            items = [f"{r.driver} ({r.status.lower()}, lap {int(r.laps)})" for _, r in dnf.iterrows()]
            lines.append("Did not finish: " + "; ".join(items) + ".")

        moved = finishers[finishers.grid > 0].assign(gain=lambda d: d.grid - d.positionOrder)
        moved = moved[moved.gain >= 5].sort_values("gain", ascending=False).head(3)
        if len(moved):
            lines.append("Biggest climbers: " + "; ".join(
                f"{r.driver} from {_ordinal(r.grid)} to {_ordinal(r.positionOrder)}"
                for _, r in moved.iterrows()) + ".")

        p = pits[pits.raceId == rid]
        if len(p):
            per_driver = p.groupby("driverId").stop.max()
            common = int(per_driver.mode().iloc[0])
            win_stops = int(per_driver.get(win.driverId, 0))
            fastest = p.sort_values("milliseconds").iloc[0]
            lines.append(
                f"Pit stops: {len(p)} in total; the most common strategy was {common} "
                f"stop{'s' if common != 1 else ''}, and the winner stopped {win_stops} "
                f"time{'s' if win_stops != 1 else ''}. Shortest time in the pit lane: "
                f"{dname[fastest.driverId]}, {fastest.milliseconds / 1000:.1f}s on lap {fastest.lap}.")

        scs = sc[sc.Race == race.key]
        if len(scs):
            items = [f"laps {int(r.Deployed)}-{int(r.Retreated) if pd.notna(r.Retreated) else '?'} "
                     f"({str(r.Cause).lower()})" for _, r in scs.iterrows()]
            lines.append(f"Safety car deployed {len(scs)} time{'s' if len(scs) > 1 else ''}: "
                         + "; ".join(items) + ".")
        else:
            lines.append("No full safety car period is recorded.")
        flags = rf[rf.Race == race.key]
        for _, r in flags.iterrows():
            lines.append(f"Red flag on lap {r.Lap}: {str(r.Incident).rstrip('.')}.")

        st = ds[ds.raceId == rid].sort_values("position")
        if len(st) >= 2:
            a, b = st.iloc[0], st.iloc[1]
            final = race["round"] == rounds_in_year[race.year] and date < pd.Timestamp.now()
            lead = "won the championship" if final else "led the championship"
            lines.append(f"After this race {dname[a.driverId]} {lead} on {a.points:g} points, "
                         f"{a.points - b.points:g} ahead of {dname[b.driverId]}.")
        ct = cs[cs.raceId == rid].sort_values("position")
        if len(ct):
            lines.append(f"{teams[ct.iloc[0].constructorId]} led the constructors' standings "
                         f"on {ct.iloc[0].points:g} points.")

        docs.append({
            "id": f"R{rid}", "race_id": int(rid), "year": int(race.year), "round": int(race["round"]),
            "race": race["name"], "circuit": c["name"], "location": c.location,
            "country": c.country, "date": str(date.date()), "title": title,
            "drivers": sorted(set(res.driver)), "teams": sorted(set(res.team)),
            "text": " ".join(lines),
        })

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return docs


def load(path: Path = config.REPORTS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

"""Station panel: GIOŚ monthly means (from the hourly archives 2023-2025 and the GIOŚ API 2026) -> city x quarter.

* A station enters a gas series only with all 15 quarters 2023Q1-2026Q3 (quarter = mean of its monthly means).
* traffic   : mean over the traffic stations of the city (Kraków: Al. Krasińskiego + ul. Kamieńskiego,
              Warsaw: Al. Niepodległości), NO2, NOx, NO
* background: mean over the background stations of the city, NO2 (Warsaw kept apart: all its background
              stations are outside the CTZ)
* weather   : nearest IMGW synoptic station of each GIOŚ station (temperature, precipitation, wind), averaged
              like the outcome
Input : data/raw/gios/stations_monthly.csv      Output: data/processed/stations_quarterly.csv"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
Q0, Q1 = "2023Q1", "2026Q3"


def build() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "data/raw/gios/stations_monthly.csv")
    m["quarter"] = pd.PeriodIndex(m.month, freq="M").asfreq("Q").astype(str)
    m = m[(m.quarter >= Q0) & (m.quarter <= Q1)]
    q = m.groupby(["code", "station_name", "city", "type", "gas", "quarter"])[["value", "tavg", "prcp", "wind"]].mean().reset_index()
    nq = len(pd.period_range(Q0, Q1, freq="Q"))
    ok = q.groupby(["code", "gas"]).quarter.transform("nunique").eq(nq) & q.groupby(["code", "gas"]).value.transform("min").gt(0)
    q = q[ok]
    out = []
    for (typ, gas), g in q.groupby(["type", "gas"]):
        if typ == "background" and gas != "NO2":
            continue
        c = g.groupby(["city", "quarter"]).agg(value=("value", "mean"), tavg=("tavg", "mean"), prcp=("prcp", "mean"),
                                               wind=("wind", "mean"), n_stations=("code", "nunique"),
                                               stations=("station_name", lambda s: "; ".join(sorted(set(s))))).reset_index()
        out.append(c.assign(source=typ, gas=gas))
    d = pd.concat(out, ignore_index=True)
    d.to_csv(ROOT / "data/processed/stations_quarterly.csv", index=False)
    return d


if __name__ == "__main__":
    d = build()
    print(d.groupby(["source", "gas"]).city.nunique())
    print(d.drop_duplicates(["source", "gas", "city"]).pivot_table(index="city", columns=["source", "gas"], values="n_stations"))

"""Run the triple study: traffic stations, background stations, satellite NO2 column.

Usage (from 06_triple_study):  python -m triple.run_study
Inputs : data/processed/stations_quarterly.csv (triple/stations.py)
         data/raw/gee/no2_weather_monthly.csv   (01_download_satellite.ipynb) – satellite part skipped if missing
Output : ../03_presentation/03_materials_tripple_study/  (Excel + figures)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import models as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
OUT = (ROOT / CFG["output_dir"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
Q = [str(p) for p in pd.period_range("2023Q1", "2026Q3", freq="Q")]
CITIES = ["Warszawa", "Kraków"]


# ------------------------------------------------------------------ designs
def station_design(source: str, gas: str, treated: list[str], X=("tavg", "prcp", "wind"), drop=()) -> M.Design:
    d = pd.read_csv(ROOT / "data/processed/stations_quarterly.csv")
    d = d[(d.source == source) & (d.gas == gas) & ~d.city.isin(drop)].rename(columns={"city": "unit", "quarter": "period"})
    d = d[d.period.isin(Q)]
    d = M.residualise(d, list(X), treated)
    R = d.pivot(index="unit", columns="period", values="r")[Q]
    controls = [u for u in R.index if u not in CITIES]
    return M.Design(R=R, treated={c: c for c in treated}, donors={c: controls for c in treated}, controls=controls,
                    donor_of={c: {u: u for u in controls} for c in treated})


def satellite_design(kind_w="small_abs", kind_k="large_abs", k_area="ctz", X=("t2m", "prcp", "wind", "ssrd")) -> M.Design:
    s = pd.read_csv(ROOT / "data/raw/gee/no2_weather_monthly.csv")
    s["period"] = pd.PeriodIndex(s.month, freq="M").asfreq("Q").astype(str)
    s = s[s.period.isin(Q)]
    q = s.groupby(["area_id", "period"])[["no2", "t2m", "prcp", "wind", "ssrd"]].mean().reset_index()
    q = q.rename(columns={"area_id": "unit", "no2": "value"})
    q["city"], q["kind"] = q.unit.str.split("|").str[0], q.unit.str.split("|").str[1]
    tw, tk = "Warszawa|ctz", f"Kraków|{k_area}"
    keep = q.unit.isin([tw, tk]) | q.kind.isin([kind_w, kind_k])
    q = M.residualise(q[keep], list(X), [tw, tk])
    R = q.pivot(index="unit", columns="period", values="r")[Q]
    controls = sorted(q[q.kind == kind_w].city.unique())
    dw = {c: f"{c}|{kind_w}" for c in controls}
    dk = {c: f"{c}|{kind_k}" for c in controls}
    return M.Design(R=R, treated={"Warszawa": tw, "Kraków": tk}, donors={"Warszawa": list(dw.values()), "Kraków": list(dk.values())},
                    controls=controls, donor_of={"Warszawa": dw, "Kraków": dk})


# ------------------------------------------------------------------ one analysis
def analyse(D: M.Design, label: str, gas: str, variant: str, keep_paths=False):
    rows, paths = [], {}
    for est in ["SC", "SDID"]:
        e = M.estimate(D, est)
        for city in D.treated:
            pl = M.placebo_single(D, est, city)
            rows.append(dict(source=label, gas=gas, variant=variant, estimator=est, unit=city,
                             n_controls=len(D.controls), **M.summarise(e[city]["att"], pl)))
            if keep_paths:
                per = list(D.R.columns); g = e[city]["g"]
                pp = []
                for c, row in D.donor_of[city].items():
                    donors = [r for cc, r in D.donor_of[city].items() if cc != c]
                    pp.append(M.EST[est](D.R.loc[row].values, D.R.loc[donors].values, g)[0])
                paths[(est, city)] = (e[city]["path"], np.array(pp), e[city]["weights"])
        if len(D.treated) == 2:
            pooled = np.mean([e[c]["att"] for c in D.treated])
            rows.append(dict(source=label, gas=gas, variant=variant, estimator=est, unit="pooled (Warsaw + Kraków)",
                             n_controls=len(D.controls), **M.summarise(pooled, M.placebo_pooled(D, est))))
        # placebo in time (each city: fake start 4 quarters earlier, data up to the real start - 1)
        for city in D.treated:
            f0, f1 = M.FAKE[city]
            per = [p for p in D.R.columns if p <= f1]
            st = {city: f0}
            Dt = M.Design(R=D.R[per], treated={city: D.treated[city]}, donors={city: D.donors[city]},
                          controls=D.controls, donor_of={city: D.donor_of[city]})
            et = M.estimate(Dt, est, start=st)
            pl = M.placebo_single(Dt, est, city, start=st)
            rows.append(dict(source=label, gas=gas, variant=variant + " | placebo in time (start −4 quarters)",
                             estimator=est, unit=city, n_controls=len(D.controls), **M.summarise(et[city]["att"], pl)))
    return rows, paths


# ------------------------------------------------------------------ figures
def plot_gaps(paths: dict, title: str, f: Path):
    cities = sorted({c for _, c in paths}, key=CITIES.index)
    fig, axes = plt.subplots(len(cities), 2, figsize=(14, 4.2 * len(cities)), dpi=140, squeeze=False)
    for i, city in enumerate(cities):
        for j, est in enumerate(["SC", "SDID"]):
            ax = axes[i, j]
            if (est, city) not in paths:
                ax.axis("off"); continue
            path, pl, _ = paths[(est, city)]
            x = np.arange(len(Q))
            for p in pl:
                ax.plot(x, 100 * (np.exp(p) - 1), color="#c8c8c8", lw=.8)
            ax.plot(x, 100 * (np.exp(path) - 1), color="#c0392b", lw=2.4, label=f"{city} (treated)")
            ax.axhline(0, color="#555", lw=.8); ax.axvline(Q.index(M.START[city]) - .5, color="#333", ls="--")
            ax.set_xticks(x[::2], Q[::2], rotation=45, fontsize=8); ax.set_ylabel("gap vs synthetic, %")
            ax.set_title(f"{city} – {est} (grey: placebo controls)", fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=12); fig.tight_layout(); fig.savefig(f); plt.close(fig)


def plot_forest(res: pd.DataFrame, f: Path):
    m = res[(res.gas == "NO2") & res.variant.isin(["main"])].copy()
    m["lab"] = m.source + " – " + m.unit
    labs = list(dict.fromkeys(m.lab))
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(labs) + 1.8), dpi=150)
    for k, (est, col) in enumerate([("SC", "#1b4f72"), ("SDID", "#d35400")]):
        s = m[m.estimator == est].set_index("lab").reindex(labs)
        yy = np.arange(len(labs)) + (k - .5) * .25
        ax.errorbar(s.effect_pct, yy, xerr=[s.effect_pct - s.ci95_low_pct, s.ci95_high_pct - s.effect_pct], fmt="o",
                    color=col, capsize=3, label=est)
        for v, y0, p in zip(s.effect_pct, yy, s.p_perm):
            ax.annotate(f"p={p:.2f}", (v, y0), xytext=(6, 2), textcoords="offset points", fontsize=7, color=col)
    ax.axvline(0, color="#333", ls="--"); ax.set_yticks(range(len(labs)), labs, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("effect on NO₂, % (95% range of effects consistent with the placebo distribution)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("NO₂: Clean Transport Zones, city level – three data sources", fontsize=11)
    fig.tight_layout(); fig.savefig(f); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    rows, weights = [], []
    # traffic stations
    for gas in ["NO2", "NOx", "NO"]:
        D = station_design("traffic", gas, CITIES)
        r, paths = analyse(D, "traffic stations", gas, "main", keep_paths=(gas == "NO2"))
        rows += r
        if gas == "NO2":
            plot_gaps(paths, "Traffic stations NO₂ – gap between treated city and its synthetic control", OUT / "gaps_traffic_NO2.png")
            weights += [dict(source="traffic stations", estimator=e, unit=c, donor=k, weight=v)
                        for (e, c), (_, _, w) in paths.items() for k, v in w.items()]
    for nm, kw in [("capitals only", dict(drop=("Bielsko-Biała", "Częstochowa", "Jastrzębie-Zdrój", "Koszalin", "Tarnów", "Włocławek"))),
                   ("without Tarnów (< 80 km from Kraków)", dict(drop=("Tarnów",))),
                   ("no weather covariates", dict(X=()))]:
        rows += analyse(station_design("traffic", "NO2", CITIES, **kw), "traffic stations", "NO2", nm)[0]
    # background stations: Kraków (inside the CTZ); Warsaw separately (all its background stations lie outside the CTZ)
    D = station_design("background", "NO2", ["Kraków"], drop=("Warszawa",))
    r, paths = analyse(D, "background stations", "NO2", "main", keep_paths=True)
    rows += r
    plot_gaps(paths, "Background stations NO₂ – Kraków (ul. Bujaka, inside the CTZ)", OUT / "gaps_background_NO2.png")
    weights += [dict(source="background stations", estimator=e, unit=c, donor=k, weight=v) for (e, c), (_, _, w) in paths.items() for k, v in w.items()]
    rows += analyse(station_design("background", "NO2", ["Kraków"], X=(), drop=("Warszawa",)), "background stations", "NO2", "no weather covariates")[0]
    rows += analyse(station_design("background", "NO2", ["Warszawa"], drop=("Kraków",)), "background stations", "NO2",
                    "Warsaw: background outside the CTZ (indirect effect)")[0]
    # satellite
    if (ROOT / "data/raw/gee/no2_weather_monthly.csv").exists():
        D = satellite_design()
        r, paths = analyse(D, "satellite NO₂ column", "NO2", "main", keep_paths=True)
        rows += r
        plot_gaps(paths, "Satellite NO₂ column (TROPOMI) – CTZ area vs size-matched city centres", OUT / "gaps_satellite_NO2.png")
        weights += [dict(source="satellite", estimator=e, unit=c, donor=k, weight=v) for (e, c), (_, _, w) in paths.items() for k, v in w.items()]
        for nm, kw in [("donors: same share of the city", dict(kind_w="small_share", kind_k="large_share")),
                       ("Kraków vs whole control cities", dict(kind_k="city")),
                       ("Kraków CTZ without industrial land", dict(k_area="ctz_no_industrial")),
                       ("no weather covariates", dict(X=()))]:
            rows += analyse(satellite_design(**kw), "satellite NO₂ column", "NO2", nm)[0]
    res = pd.DataFrame(rows)
    plot_forest(res, OUT / "summary_NO2_three_sources.png")
    with pd.ExcelWriter(OUT / "results_triple_study.xlsx") as w:
        res[res.variant == "main"].to_excel(w, sheet_name="main", index=False)
        res.to_excel(w, sheet_name="all_specifications", index=False)
        pd.DataFrame(weights).to_excel(w, sheet_name="donor_weights", index=False)
        pd.DataFrame({"note": [M.__doc__]}).to_excel(w, sheet_name="method", index=False)
    pd.set_option("display.width", 250)
    print(res[["source", "gas", "variant", "estimator", "unit", "n_controls", "effect_pct", "p_perm", "ci95_low_pct",
               "ci95_high_pct"]].round(3).to_string())


if __name__ == "__main__":
    main()

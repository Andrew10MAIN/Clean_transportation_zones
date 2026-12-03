"""Figures for LEZ_triple_study.pptx (Low Emission Zone wording, pre-treatment fit, forest plot).

Usage (from 06_triple_study):  python -m triple.make_lez_figs
Needs the outputs of triple.run_study (results_triple_study.xlsx) and the same input data.
Writes lez_*.png to ../03_presentation/03_materials_tripple_study/
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .run_study import OUT, Q, plt, satellite_design, station_design

CITIES = ["Warszawa", "Kraków"]
EN = {"Warszawa": "Warsaw", "Kraków": "Kraków"}
RED, BLUE, GREY = "#b03a2e", "#1f4e79", "#c8c8c8"


def paths_for(D: M.Design, est: str):
    """treated gap path, synthetic-vs-treated levels and placebo gap paths per treated city"""
    out = {}
    for city, row in D.treated.items():
        g = Q.index(M.START[city])
        y = D.R.loc[row, Q].values
        path, w = M.EST[est](y, D.R.loc[D.donors[city], Q].values, g)
        pl = []
        for c, r in D.donor_of[city].items():
            donors = [rr for cc, rr in D.donor_of[city].items() if cc != c]
            pl.append(M.EST[est](D.R.loc[r, Q].values, D.R.loc[donors, Q].values, g)[0])
        out[city] = dict(path=path, pl=np.array(pl), g=g, y=y - y[:g].mean())
    return out


def gaps_fig(designs: dict, title: str, fname: str):
    rows = [(src, city) for src, D in designs.items() for city in D.treated]
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 3.6 * len(rows)), dpi=150, squeeze=False)
    for i, (src, city) in enumerate(rows):
        for j, est in enumerate(["SC", "SDID"]):
            p = paths_for(designs[src], est)[city]
            ax, x = axes[i, j], np.arange(len(Q))
            for q in p["pl"]:
                ax.plot(x, 100 * (np.exp(q) - 1), color=GREY, lw=.8)
            ax.plot(x, 100 * (np.exp(p["path"]) - 1), color=RED, lw=2.4)
            ax.axhline(0, color="#555", lw=.8)
            ax.axvline(p["g"] - .5, color="#333", ls="--", lw=1)
            ax.text(p["g"] - .4, ax.get_ylim()[1] * .9, "LEZ in force", fontsize=8, color="#333")
            ax.set_xticks(x[::2], Q[::2], rotation=45, fontsize=8)
            ax.set_ylabel("gap vs synthetic control, %", fontsize=9)
            ax.set_title(f"{EN[city]} – {est}   (red: treated, grey: placebo controls)", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


def fit_fig(designs: dict, fname: str):
    """SC analogue of the parallel-trends check: treated vs synthetic before the LEZ, pre-RMSPE rank"""
    cases = [(src, city) for src, D in designs.items() for city in D.treated]
    fig, axes = plt.subplots(1, len(cases), figsize=(3.3 * len(cases), 3.4), dpi=170, sharey=False)
    rows = []
    for ax, (src, city) in zip(axes, cases):
        p = paths_for(designs[src], "SC")[city]
        g, x = p["g"], np.arange(len(Q))
        synth = p["y"] - p["path"]
        rm = np.sqrt(np.mean(p["path"][:g] ** 2))
        rm_pl = np.sqrt(np.mean(p["pl"][:, :g] ** 2, axis=1))
        rank = int((rm_pl < rm).sum()) + 1
        rows.append(dict(source=src, city=EN[city], pre_rmspe_pct=100 * rm, placebo_median_pct=100 * np.median(rm_pl),
                         rank=rank, n=len(rm_pl) + 1))
        ax.plot(x, 100 * p["y"], color=RED, lw=2.2, label="treated")
        ax.plot(x, 100 * synth, color=BLUE, lw=2, ls="--", label="synthetic control")
        ax.axvline(g - .5, color="#333", ls=":", lw=1)
        ax.axvspan(g - .5, len(Q) - .5, color="#f2e6e4", zorder=0)
        ax.set_xticks(x[::3], Q[::3], rotation=45, fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(f"{src}\n{EN[city]}: pre-RMSPE {100 * rm:.1f}%\n(rank {rank} of {len(rm_pl) + 1}; placebo median {100 * np.median(rm_pl):.1f}%)",
                     fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("log NO₂ net of weather, ×100 (demeaned)", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)
    return pd.DataFrame(rows)


def forest_fig(fname: str):
    r = pd.read_excel(OUT / "results_triple_study.xlsx", sheet_name="main")
    r = r[r.gas == "NO2"].copy()
    r["unit"] = r.unit.replace({"Warszawa": "Warsaw", "pooled (Warsaw + Kraków)": "pooled"})
    r["source"] = r.source.replace({"satellite NO₂ column": "satellite column"})
    r["lab"] = r.source + " – " + r.unit
    labs = list(dict.fromkeys(r.lab))
    fig, ax = plt.subplots(figsize=(10, .55 * len(labs) + 1.4), dpi=170)
    for k, (est, col) in enumerate([("SC", BLUE), ("SDID", "#c0641a")]):
        s = r[r.estimator == est].set_index("lab").reindex(labs)
        yy = np.arange(len(labs)) + (k - .5) * .28
        ax.errorbar(s.effect_pct, yy, xerr=[s.effect_pct - s.ci95_low_pct, s.ci95_high_pct - s.effect_pct], fmt="o",
                    color=col, capsize=3, label=est, ms=5)
        for v, y0, pv in zip(s.effect_pct, yy, s.p_perm):
            ax.annotate(f"{v:+.1f}%  p={pv:.2f}", (v, y0), xytext=(6, 2), textcoords="offset points", fontsize=7, color=col)
    ax.axvline(0, color="#333", ls="--", lw=1)
    ax.set_yticks(range(len(labs)), labs, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("effect of the Low Emission Zone on NO₂, %  (bars: 95% range consistent with the placebo distribution)", fontsize=9)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


def main():
    tr = station_design("traffic", "NO2", CITIES)
    bg = station_design("background", "NO2", ["Kraków"], drop=("Warszawa",))
    sat = satellite_design()
    gaps_fig({"traffic": tr}, "Traffic stations, NO₂: treated city minus its synthetic control", "lez_gaps_traffic.png")
    gaps_fig({"background": bg}, "Background station, NO₂: Kraków (ul. Bujaka, inside the LEZ) minus its synthetic control",
             "lez_gaps_background.png")
    gaps_fig({"satellite": sat}, "Satellite NO₂ column (TROPOMI): LEZ area minus size-matched control-city centres",
             "lez_gaps_satellite.png")
    fit = fit_fig({"Traffic stations": tr, "Background station": bg, "Satellite column": sat}, "lez_pretreatment_fit.png")
    fit.to_csv(OUT / "lez_pretreatment_fit.csv", index=False)
    print(fit.to_string())
    forest_fig("lez_forest_NO2.png")


if __name__ == "__main__":
    main()

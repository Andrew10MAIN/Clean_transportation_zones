"""Maps for LEZ_triple_study.pptx: treated and control cities per data source; close-ups of the two LEZ.

Usage (from 06_triple_study):  python -m triple.make_lez_maps  [path to gios_stacje.gpkg] [path to voivodeships.geojson]
Defaults: ../01_experimenting/01_data/02_cache/gios_stacje.gpkg, ../05_spatial_dynamics/data/raw/boundaries/voivodeships.geojson
"""
from __future__ import annotations

import sys

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .run_study import OUT, ROOT

ST = sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "01_experimenting/01_data/02_cache/gios_stacje.gpkg"
VO = sys.argv[2] if len(sys.argv) > 2 else ROOT.parent / "05_spatial_dynamics/data/raw/boundaries/voivodeships.geojson"
RED, BLUE, GREEN, GREY = "#b03a2e", "#1f4e79", "#4a7c59", "#7f7f7f"
CRS = 2180


def units():
    q = pd.read_csv(ROOT / "data/processed/stations_quarterly.csv")
    q = q[q.gas == "NO2"]
    tr = set(q[q.source == "traffic"].city)
    bg = set(q[q.source == "background"].city)
    sat = set(gpd.read_file(ROOT / "data/raw/boundaries/areas.geojson").city)
    return tr, bg, sat


def poland_map():
    tr, bg, sat = units()
    vo = gpd.read_file(VO).to_crs(CRS)
    ci = gpd.read_file(ROOT / "data/raw/boundaries/cities_powiaty.geojson").to_crs(CRS)
    name = "city" if "city" in ci.columns else [c for c in ci.columns if c != "geometry"][0]
    ci["pt"] = ci.geometry.representative_point()
    fig, ax = plt.subplots(figsize=(7.2, 6.8), dpi=180)
    vo.boundary.plot(ax=ax, color="#9a9a9a", lw=.5)
    for _, r in ci.iterrows():
        c = r[name]
        if c not in sat | tr | bg:
            continue
        treated = c in ("Warszawa", "Kraków")
        k = (c in tr) + (c in bg) + (c in sat)
        col = RED if treated else (BLUE if k == 3 else GREEN if c in tr else GREY)
        ax.add_patch(plt.Circle((r.pt.x, r.pt.y), 9000 if treated else 6500, color=col, zorder=3))
        lab = "".join(s for s, ok in (("T", c in tr), ("B", c in bg), ("S", c in sat)) if ok)
        off = {"Kraków": (7, 5), "Tarnów": (-10, -12), "Jastrzębie-Zdrój": (-92, -10), "Częstochowa": (6, -10),
               "Kielce": (7, 2), "Bielsko-Biała": (6, -9), "Katowice": (6, 2), "Toruń": (6, -9)}.get(c, (6, 4))
        ax.annotate(f"{c} ({lab})", (r.pt.x, r.pt.y), xytext=off, textcoords="offset points",
                    fontsize=7, fontweight="bold" if treated else "normal", color="#222")
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=RED, ms=8, label="treated: Warsaw (LEZ 2025), Kraków (LEZ 2026)"),
                       Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="control in all three studies"),
                       Line2D([], [], marker="o", ls="", color=GREEN, ms=7, label="control: traffic + one other source"),
                       Line2D([], [], marker="o", ls="", color=GREY, ms=7, label="control: background and/or satellite")],
              loc="lower left", fontsize=7, frameon=False, title="T traffic · B background · S satellite", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "lez_map_poland.png")
    plt.close(fig)


def closeups():
    st = gpd.read_file(ST).to_crs(CRS)
    m = pd.read_csv(ROOT / "data/raw/gios/stations_monthly.csv")[["code", "city", "type"]].drop_duplicates("code")
    q = pd.read_csv(ROOT / "data/processed/stations_quarterly.csv")
    used = {s.strip() for v in q.stations.dropna() for s in v.split(";")}
    st = st.merge(m, left_on="kod", right_on="code")
    st = st[st.nazwa.isin(used) | st.nazwa.str.replace("  ", " ").isin(used)]
    lez = gpd.read_file(ROOT / "data/raw/boundaries/ctz_zones.geojson").to_crs(CRS)
    ar = gpd.read_file(ROOT / "data/raw/boundaries/areas.geojson").to_crs(CRS)
    ci = gpd.read_file(ROOT / "data/raw/boundaries/cities_powiaty.geojson").to_crs(CRS)
    name = "city" if "city" in ci.columns else [c for c in ci.columns if c != "geometry"][0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=180)
    for ax, (city, en, lcity, start) in zip(axes, [("Warszawa", "Warsaw", "Warsaw", "in force from 2024-07, treated from 2025"),
                                                   ("Kraków", "Kraków", "Kraków", "in force from 2026-01, treated from 2026")]):
        ci[ci[name] == city].boundary.plot(ax=ax, color=GREY, lw=.8)
        z = lez[lez.city == lcity]
        z.plot(ax=ax, color=RED, alpha=.15)
        z.boundary.plot(ax=ax, color=RED, lw=1.4, ls="--")
        s = st[st.city == city]
        inside = s.within(z.union_all())
        for typ, mk, col in [("traffic", "^", RED), ("background", "s", BLUE)]:
            ss = s[s["type"] == typ]
            ax.scatter(ss.geometry.x, ss.geometry.y, marker=mk, s=70, color=col, edgecolor="white", zorder=4)
            for _, r in ss.iterrows():
                ax.annotate(r.nazwa.split(",")[-1].strip(), (r.geometry.x, r.geometry.y), xytext=(5, 4),
                            textcoords="offset points", fontsize=7,
                            fontweight="bold" if inside.loc[r.name] else "normal")
        ax.set_title(f"{en}: Low Emission Zone ({z.area.sum() / 1e6:.0f} km²), {start}", fontsize=9)
        ax.set_axis_off()
        ax.set_aspect("equal")
    axes[1].legend(handles=[Patch(facecolor=RED, alpha=.25, edgecolor=RED, ls="--", label="LEZ = treated area of the satellite study"),
                            Line2D([], [], marker="^", ls="", color=RED, ms=8, label="GIOŚ traffic station"),
                            Line2D([], [], marker="s", ls="", color=BLUE, ms=7, label="GIOŚ background station"),
                            Line2D([], [], color=GREY, lw=1, label="city boundary")],
                   loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "lez_map_closeups.png")
    plt.close(fig)


if __name__ == "__main__":
    poland_map()
    closeups()

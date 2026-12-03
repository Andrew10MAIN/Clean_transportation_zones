"""GHSL R2023A (JRC) 1 km grids -> cells around the study cities -> totals per zone.

Products (World Mollweide, ESRI:54009, 1 km cells):
  GHS-POP      residential population per cell              E2015, E2020, E2025 (2025 = projection)
  GHS-BUILT-S  built-up surface (m²) per cell, total and NRES E2015, E2020, E2025 / NRES E2020
  GHS-BUILT-V  built-up volume (m³) per cell, total and NRES  E2015, E2020, E2025 / NRES E2020
Source: https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/ (open data, cite JRC; Schiavina et al. 2023; Pesaresi et al. 2023).
GHS-BUILT-H (height) exists only at 100 m (E2018) and is not used here.

Steps
  1. download_tiles()  -> data/raw/ghsl/tiles/*.zip   (7 tiles of 1000 x 1000 km cover London, Madrid and Poland)
  2. extract_cells()   -> data/raw/ghsl/ghsl_1km_cells.csv  (one row per 1 km cell in a window around each city)
  3. zone_totals(zones)-> population, built-up surface/volume, coverage and intensity for any polygons
"""
from __future__ import annotations

import json
import math
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ghsl"
BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
CRS = "ESRI:54009"
NODATA = -200

PRODUCTS = {  # column name: (family folder, product id)
    "pop_e2015": ("GHS_POP_GLOBE_R2023A", "GHS_POP_E2015_GLOBE_R2023A_54009_1000"),
    "pop_e2020": ("GHS_POP_GLOBE_R2023A", "GHS_POP_E2020_GLOBE_R2023A_54009_1000"),
    "pop_e2025": ("GHS_POP_GLOBE_R2023A", "GHS_POP_E2025_GLOBE_R2023A_54009_1000"),
    "built_s_e2015": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2015_GLOBE_R2023A_54009_1000"),
    "built_s_e2020": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_1000"),
    "built_s_e2025": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2025_GLOBE_R2023A_54009_1000"),
    "built_s_nres_e2020": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E2020_GLOBE_R2023A_54009_1000"),
    "built_v_e2015": ("GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_E2015_GLOBE_R2023A_54009_1000"),
    "built_v_e2020": ("GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_E2020_GLOBE_R2023A_54009_1000"),
    "built_v_e2025": ("GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_E2025_GLOBE_R2023A_54009_1000"),
    "built_v_nres_e2020": ("GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_NRES_E2020_GLOBE_R2023A_54009_1000"),
}
TILES = ["R3_C18", "R3_C19", "R4_C18", "R4_C19", "R5_C18", "R3_C20", "R4_C20"]   # London, Madrid, Poland
TILE_SIZE, X_ORIGIN, Y_ORIGIN = 1_000_000, -18_041_000, 9_000_000               # GHSL tiling of the 54009 grid

# extra cities (lon/lat bounding boxes of the municipality); Polish cities come from cities_powiaty.geojson
EXTRA_BBOX = {"London": (-0.52, 51.28, 0.34, 51.70), "Madrid": (-3.89, 40.31, -3.52, 40.65)}
MARGIN_M = 10_000


def tile_of(x: float, y: float) -> str:
    return f"R{int((Y_ORIGIN - y) // TILE_SIZE) + 1}_C{int((x - X_ORIGIN) // TILE_SIZE) + 1}"


def tile_path(prod: str, tile: str) -> Path:
    return RAW / "tiles" / f"{prod}_V1_0_{tile}.zip"


def download_tiles(products=PRODUCTS, tiles=TILES, verbose=True) -> None:
    (RAW / "tiles").mkdir(parents=True, exist_ok=True)
    for col, (fam, prod) in products.items():
        for t in tiles:
            f = tile_path(prod, t)
            if f.exists() and f.stat().st_size > 0:
                continue
            url = f"{BASE}/{fam}/{prod}/V1-0/tiles/{prod}_V1_0_{t}.zip"
            urllib.request.urlretrieve(url, f)
            if verbose:
                print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB", flush=True)


def windows(margin=MARGIN_M) -> list:
    """[name, x_left, y_top, n_cols, n_rows] in 54009 metres, snapped to the 1 km grid"""
    tr = Transformer.from_crs(4326, CRS, always_xy=True)
    ci = gpd.read_file(ROOT / "data/raw/boundaries/cities_powiaty.geojson").to_crs(4326)
    name = [c for c in ci.columns if c != "geometry"][0]
    cities = sorted(set(gpd.read_file(ROOT / "data/raw/boundaries/areas.geojson").city))
    bb = {c: tuple(ci[ci[name] == c].total_bounds) for c in cities} | EXTRA_BBOX
    out = []
    for n, (lon0, lat0, lon1, lat1) in bb.items():
        xs, ys = zip(*[tr.transform(a, b) for a in (lon0, lon1) for b in (lat0, lat1)])
        x0 = math.floor((min(xs) - margin) / 1000) * 1000
        x1 = math.ceil((max(xs) + margin) / 1000) * 1000
        y0 = math.floor((min(ys) - margin) / 1000) * 1000
        y1 = math.ceil((max(ys) + margin) / 1000) * 1000
        out.append([n, x0, y1, (x1 - x0) // 1000, (y1 - y0) // 1000])
    return out


def _read_tile(zpath: Path) -> tuple[np.ndarray, float, float]:
    import rasterio
    with zipfile.ZipFile(zpath) as z:
        tif = [n for n in z.namelist() if n.endswith(".tif")][0]
    with rasterio.open(f"zip://{zpath.as_posix()}!/{tif}") as r:
        return r.read(1).astype("float32"), r.transform.c, r.transform.f


def extract_cells(wins=None, out=RAW / "ghsl_1km_cells.csv") -> pd.DataFrame:
    wins = wins or windows()
    frames = []
    for n, x0, y1, w, h in wins:
        r, c = np.mgrid[0:h, 0:w]
        frames.append(pd.DataFrame({"window": n, "x_moll": (x0 + c * 1000 + 500).ravel(), "y_moll": (y1 - r * 1000 - 500).ravel()}))
    cells = pd.concat(frames, ignore_index=True)
    for col, (fam, prod) in PRODUCTS.items():
        vals = np.full(len(cells), np.nan, "float32")
        for t in TILES:
            a, tx, ty = _read_tile(tile_path(prod, t))
            cc = ((cells.x_moll.values - tx) // 1000).astype(int)
            rr = ((ty - cells.y_moll.values) // 1000).astype(int)
            ok = (cc >= 0) & (cc < a.shape[1]) & (rr >= 0) & (rr < a.shape[0])
            vals[ok] = a[rr[ok], cc[ok]]
        vals[vals <= NODATA] = np.nan
        cells[col] = vals
        print(col, "done", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out, index=False)
    return cells


def load_cells(path=RAW / "ghsl_1km_cells.csv") -> gpd.GeoDataFrame:
    c = pd.read_csv(path)
    return gpd.GeoDataFrame(c, geometry=shapely.box(c.x_moll - 500, c.y_moll - 500, c.x_moll + 500, c.y_moll + 500), crs=CRS)


def zone_totals(zones: gpd.GeoDataFrame, cells: gpd.GeoDataFrame | None = None, epoch="e2020") -> pd.DataFrame:
    """area-weighted totals of 1 km cells inside each polygon (column 'zone' + optional 'city').
    coverage = built-up surface / zone area; intensity = built-up volume / zone area (m³/m², ~ mean built height over the
    whole zone); nres_share = non-residential share of built-up surface."""
    cells = load_cells() if cells is None else cells
    z = zones.to_crs(CRS).copy()
    z["geometry"] = shapely.make_valid(z.geometry.values)
    tree = shapely.STRtree(cells.geometry.values)
    rows = []
    for _, r in z.iterrows():
        idx = tree.query(r.geometry, predicate="intersects")
        frac = shapely.area(shapely.intersection(cells.geometry.values[idx], r.geometry)) / 1e6
        s = cells.iloc[idx]
        tot = {k: float(np.nansum(s[k].values * frac)) for k in PRODUCTS}
        km2 = r.geometry.area / 1e6
        rows.append({"zone": r["zone"], "city": r.get("city", r["zone"]), "area_km2": km2,
                     "population": tot[f"pop_{epoch}"], "pop_density_km2": tot[f"pop_{epoch}"] / km2,
                     "built_coverage_pct": 100 * tot[f"built_s_{epoch}"] / (km2 * 1e6),
                     "built_intensity_m3_m2": tot[f"built_v_{epoch}"] / (km2 * 1e6),
                     "nres_share_pct": 100 * tot["built_s_nres_e2020"] / tot["built_s_e2020"] if tot["built_s_e2020"] else np.nan,
                     **{f"pop_{e}": tot[f"pop_{e}"] for e in ("e2015", "e2020", "e2025")}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    download_tiles()
    extract_cells()


# ---------------------------------------------------------------------------------------------- 100 m grids (4 cities)
PRODUCTS_100 = {  # column: (family, product id, tile list per city decided by tile_of)
    "built_s_e2020": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_E2020_GLOBE_R2023A_54009_100"),
    "built_s_nres_e2020": ("GHS_BUILT_S_GLOBE_R2023A", "GHS_BUILT_S_NRES_E2020_GLOBE_R2023A_54009_100"),
    "built_v_e2020": ("GHS_BUILT_V_GLOBE_R2023A", "GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100"),
    "built_h_anbh_e2018": ("GHS_BUILT_H_GLOBE_R2023A", "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100"),
    "pop_e2020": ("GHS_POP_GLOBE_R2023A", "GHS_POP_E2020_GLOBE_R2023A_54009_100"),
}
CITY_BBOX_100 = {"London": (-0.52, 51.28, 0.34, 51.70), "Madrid": (-3.89, 40.31, -3.52, 40.65)}   # + Warszawa, Kraków from cities_powiaty
G100 = RAW / "g100"


def windows_100(margin=2000) -> dict:
    tr = Transformer.from_crs(4326, CRS, always_xy=True)
    ci = gpd.read_file(ROOT / "data/raw/boundaries/cities_powiaty.geojson").to_crs(4326)
    name = [c for c in ci.columns if c != "geometry"][0]
    bb = CITY_BBOX_100 | {c: tuple(ci[ci[name] == c].total_bounds) for c in ("Warszawa", "Kraków")}
    out = {}
    for n, (a, b, c, d) in bb.items():
        xs, ys = zip(*[tr.transform(x, y) for x in (a, c) for y in (b, d)])
        x0 = math.floor((min(xs) - margin) / 100) * 100
        x1 = math.ceil((max(xs) + margin) / 100) * 100
        y0 = math.floor((min(ys) - margin) / 100) * 100
        y1 = math.ceil((max(ys) + margin) / 100) * 100
        out[n] = (x0, y1, (x1 - x0) // 100, (y1 - y0) // 100)
    return out


def download_extract_100() -> None:
    """download the 100 m tiles that cover the four cities and keep only the city windows (npz per city)"""
    import rasterio
    from rasterio.windows import from_bounds
    G100.mkdir(parents=True, exist_ok=True)
    (RAW / "tiles100").mkdir(parents=True, exist_ok=True)
    for city, (x0, y1, w, h) in windows_100().items():
        x1, y0 = x0 + w * 100, y1 - h * 100
        tiles = sorted({tile_of(x, y) for x in (x0, x1 - 1) for y in (y0 + 1, y1)})
        arrs = {}
        for col, (fam, prod) in PRODUCTS_100.items():
            a = np.full((h, w), np.nan, "float32")
            for t in tiles:
                f = RAW / "tiles100" / f"{prod}_V1_0_{t}.zip"
                if not f.exists():
                    urllib.request.urlretrieve(f"{BASE}/{fam}/{prod}/V1-0/tiles/{prod}_V1_0_{t}.zip", f)
                with zipfile.ZipFile(f) as z:
                    tif = [n for n in z.namelist() if n.endswith(".tif")][0]
                with rasterio.open(f"zip://{f.as_posix()}!/{tif}") as r:
                    win = from_bounds(x0, y0, x1, y1, r.transform)
                    v = r.read(1, window=win, boundless=True, fill_value=np.nan).astype("float32")
                    nd = r.nodata
                v = np.where((v == nd) | (v < 0), np.nan, v) if nd is not None else np.where(v < 0, np.nan, v)
                a = np.where(np.isnan(a), v[:h, :w], a)
            arrs[col] = a
            print(city, col, flush=True)
        np.savez_compressed(G100 / f"ghsl_100m_{city}.npz", x_left=x0, y_top=y1, **arrs)


def zone_totals_100(zones: gpd.GeoDataFrame) -> pd.DataFrame:
    """totals of 100 m cells whose centre lies in each polygon (zones: columns zone, city; city = npz name)."""
    z = zones.to_crs(CRS)
    rows = []
    for _, r in z.iterrows():
        d = np.load(G100 / f"ghsl_100m_{r['city']}.npz")
        a = d["built_s_e2020"]
        h, w = a.shape
        xs = d["x_left"] + 50 + 100 * np.arange(w)
        ys = d["y_top"] - 50 - 100 * np.arange(h)
        X, Y = np.meshgrid(xs, ys)
        m = shapely.contains_xy(shapely.make_valid(r.geometry), X, Y)
        km2 = r.geometry.area / 1e6
        tot = {k: float(np.nansum(d[k][m])) for k in PRODUCTS_100 if k != "built_h_anbh_e2018"}
        hgt, bs = d["built_h_anbh_e2018"][m], d["built_s_e2020"][m]
        ok = ~np.isnan(hgt) & (bs > 0)
        rows.append({"zone": r["zone"], "city": r["city"], "area_km2": km2,
                     "population": tot["pop_e2020"], "pop_density_km2": tot["pop_e2020"] / km2,
                     "built_area_km2": tot["built_s_e2020"] / 1e6,
                     "built_coverage_pct": 100 * tot["built_s_e2020"] / (km2 * 1e6),
                     "built_intensity_m3_m2": tot["built_v_e2020"] / (km2 * 1e6),
                     "mean_building_height_m": float(np.average(hgt[ok], weights=bs[ok])) if ok.any() else np.nan,
                     "nres_share_pct": 100 * tot["built_s_nres_e2020"] / tot["built_s_e2020"] if tot["built_s_e2020"] else np.nan})
    return pd.DataFrame(rows)

"""Monthly satellite NO2 and ERA5-Land weather per area (Google Earth Engine).

* no2      : TROPOMI tropospheric NO2 column (COPERNICUS/S5P/OFFL/L3_NO2), monthly mean of all valid
             overpasses, area mean [µmol/m²]; no2_n = mean number of valid overpasses per pixel in the month
* t2m, prcp, wind, ssrd : ERA5-Land daily aggregates (ECMWF/ERA5_LAND/DAILY_AGGR), monthly mean of the
             available days: temperature [°C], precipitation [mm/day], wind speed from daily mean u/v [m/s],
             surface solar radiation [MJ/m²/day]
Output: data/raw/gee/no2_weather_monthly.csv (one row per area and month); months already saved are skipped."""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/gee/no2_weather_monthly.csv"
log = logging.getLogger(__name__)


def initialize(cfg: dict):
    """login with the Ukraine project's helper (same GCP project, cached credentials)"""
    f = Path(cfg["ukraine_project"]) / "src" / "gee_extract.py"
    spec = importlib.util.spec_from_file_location("ukr_gee", f)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.initialize(cfg["gee_project"])


def month_image(ee, month: str):
    start = ee.Date(month + "-01"); end = start.advance(1, "month")
    no2c = (ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2").filterDate(start, end)
            .select("tropospheric_NO2_column_number_density"))
    no2 = no2c.mean().multiply(1e6).rename("no2")
    n = no2c.count().rename("no2_n")
    era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(start, end)
    e = era.mean()
    t2m = e.select("temperature_2m").subtract(273.15).rename("t2m")
    prcp = e.select("total_precipitation_sum").multiply(1000).rename("prcp")
    u, v = e.select("u_component_of_wind_10m"), e.select("v_component_of_wind_10m")
    wind = u.pow(2).add(v.pow(2)).sqrt().rename("wind")
    ssrd = e.select("surface_solar_radiation_downwards_sum").divide(1e6).rename("ssrd")
    return ee.Image.cat([no2, n, t2m, prcp, wind, ssrd]), era.size()


def run(cfg: dict) -> pd.DataFrame:
    import ee
    initialize(cfg)
    areas = gpd.read_file(ROOT / "data/raw/boundaries/areas.geojson")
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__), {"area_id": a})
                               for a, g in zip(areas.area_id, areas.geometry)])
    months = [str(p) for p in pd.period_range(cfg["months"][0], cfg["months"][1], freq="M")]
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["month"])
    rows = [done]
    for mth in months:
        if mth in set(done["month"].astype(str)):
            continue
        img, n_days = month_image(ee, mth)
        res = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=1000, tileScale=2).getInfo()
        d = pd.DataFrame([f["properties"] for f in res["features"]])
        d["month"] = mth
        d["era5_days"] = n_days.getInfo()
        rows.append(d)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(rows, ignore_index=True).to_csv(OUT, index=False)      # saved after every month
        print(mth, "ok", flush=True)
    out = pd.concat(rows, ignore_index=True)
    return out

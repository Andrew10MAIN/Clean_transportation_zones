"""Areas for the satellite part.

Treated  : Warsaw CTZ (36.5 km²), Kraków CTZ (196 km²), Kraków CTZ without OSM industrial land (robustness).
Controls : for every control city, areas around the city centre (main square / city hall), clipped to the city:
  small_abs  - 36.5 km²  (= Warsaw CTZ)          -> donors for Warsaw (main)
  large_abs  - 196 km²   (= Kraków CTZ; whole city if smaller) -> donors for Kraków (main)
  small_share- the same share of the city as the Warsaw CTZ of Warsaw   (robustness)
  large_share- the same share of the city as the Kraków CTZ of Kraków   (robustness)
  city       - whole city                          (robustness for Kraków)
Output: data/raw/boundaries/areas.geojson (EPSG:4326)."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "data/raw/boundaries"
CENTRES = {   # lat, lon of the city centre (main square / city hall)
    "Białystok": (53.1325, 23.1588), "Bydgoszcz": (53.1232, 18.0003), "Gdańsk": (54.3485, 18.6530),
    "Gorzów Wielkopolski": (52.7310, 15.2400), "Katowice": (50.2590, 19.0220), "Kielce": (50.8703, 20.6290),
    "Lublin": (51.2475, 22.5684), "Łódź": (51.7700, 19.4570), "Olsztyn": (53.7780, 20.4800), "Opole": (50.6680, 17.9230),
    "Poznań": (52.4083, 16.9340), "Rzeszów": (50.0373, 22.0049), "Szczecin": (53.4290, 14.5530),
    "Toruń": (53.0100, 18.6045), "Wrocław": (51.1100, 17.0320), "Zielona Góra": (51.9390, 15.5050),
    "Bielsko-Biała": (49.8225, 19.0446), "Częstochowa": (50.8110, 19.1200), "Jastrzębie-Zdrój": (49.9570, 18.5800),
    "Koszalin": (54.1900, 16.1820), "Tarnów": (50.0125, 20.9880), "Włocławek": (52.6600, 19.0700),
}


def clipped_circle(centre, city, target_m2):
    """circle around `centre` clipped to `city` with area `target_m2` (whole city if it is smaller)"""
    if city.area <= target_m2:
        return city
    lo, hi = 100.0, 80000.0
    for _ in range(60):
        r = (lo + hi) / 2
        if centre.buffer(r, 128).intersection(city).area < target_m2:
            lo = r
        else:
            hi = r
    return centre.buffer(hi, 128).intersection(city)


def build(cities: list[str]) -> gpd.GeoDataFrame:
    ctz = gpd.read_file(B / "ctz_zones.geojson").to_crs(3035)
    pw = gpd.read_file(B / "cities_powiaty.geojson").to_crs(3035)
    pw["geometry"] = pw.geometry.buffer(0)
    city = dict(zip(pw.city, pw.geometry))
    wz, kz = ctz[ctz.city == "Warsaw"].geometry.iloc[0], ctz[ctz.city == "Kraków"].geometry.iloc[0]
    ind = gpd.read_file(B / "krakow_ctz_industrial_osm2023.geojson").to_crs(3035).geometry.iloc[0]
    share = {"small": wz.area / city["Warszawa"].area, "large": kz.area / city["Kraków"].area}
    rows = [dict(area_id="Warszawa|ctz", city="Warszawa", role="treated", kind="ctz", geometry=wz),
            dict(area_id="Kraków|ctz", city="Kraków", role="treated", kind="ctz", geometry=kz),
            dict(area_id="Kraków|ctz_no_industrial", city="Kraków", role="treated", kind="ctz_no_industrial",
                 geometry=kz.difference(ind))]
    for c in cities:
        lat, lon = CENTRES[c]
        p = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(3035).iloc[0]
        g = city[c]
        for kind, target in [("small_abs", wz.area), ("large_abs", kz.area),
                             ("small_share", share["small"] * g.area), ("large_share", share["large"] * g.area)]:
            rows.append(dict(area_id=f"{c}|{kind}", city=c, role="control", kind=kind, geometry=clipped_circle(p, g, target)))
        rows.append(dict(area_id=f"{c}|city", city=c, role="control", kind="city", geometry=g))
    out = gpd.GeoDataFrame(rows, crs=3035)
    out["km2"] = (out.area / 1e6).round(1)
    out["km2"] = (out.area / 1e6).round(1)
    out["geometry"] = out.geometry.simplify(20)          # 20 m tolerance: small Earth Engine requests
    out.to_crs(4326).to_file(B / "areas.geojson", driver="GeoJSON")
    return out

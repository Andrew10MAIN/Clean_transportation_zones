"""Comparison of the four LEZ cities (London, Madrid, Warsaw, Kraków): urban form of the zone and of the city.

Zones
  London  Greater London (OSM admin_level 5, 1 Jan 2019); ULEZ 2019 = Congestion Charge Zone (OSM relation 3045928)
  Madrid  municipality (OSM admin_level 8, 1 Jan 2018); Madrid Central approximated by Distrito Centro (OSM admin_level 9):
          5.2 km² vs the official 4.72 km², the perimeter streets of the district were outside the zone
  Warsaw, Kraków  city = powiat boundary, LEZ = adopted zone (data/raw/boundaries)
Metrics
  GHSL 100 m (ghsl.zone_totals_100): population, built-up area and coverage, built volume per m², mean building height
  OSM (osm_compare.zone_metrics): road density by class, public-transport stops, OSM building coverage
Output: ../03_presentation/03_materials_tripple_study/city_comparison.xlsx (+ zones geojson in data/processed)
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import osmium
import pandas as pd
import shapely
from shapely.ops import linemerge, polygonize

from . import ghsl, osm_compare as O

ROOT = Path(__file__).resolve().parents[1]
OUT = (ROOT / "../03_presentation/03_materials_tripple_study").resolve()
ULEZ_RELATION = 3045928


def ulez_2019(pbf=O.CITIES["London"]["pbf"]) -> shapely.Geometry:
    """polygon of the London Congestion Charge Zone (= central ULEZ, April 2019) from its OSM relation"""
    ids = set()
    for o in osmium.FileProcessor(str(pbf)).with_filter(osmium.filter.EntityFilter(osmium.osm.RELATION)):
        if o.id == ULEZ_RELATION:
            ids = {m.ref for m in o.members if m.type == "w"}
            break
    wkb = osmium.geom.WKBFactory()
    lines = [shapely.from_wkb(wkb.create_linestring(o))
             for o in osmium.FileProcessor(str(pbf)).with_locations().with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
             if o.id in ids]
    return shapely.union_all(list(polygonize(linemerge(lines))))


def build_zones(london_pbf=None) -> gpd.GeoDataFrame:
    rows = []
    lon = O.load("London")
    rows.append(("London", "city", O.city_boundary("London", lon).geometry.iloc[0]))
    rows.append(("London", "LEZ", ulez_2019(london_pbf or O.CITIES["London"]["pbf"])))
    mad = O.load("Madrid")
    rows.append(("Madrid", "city", O.city_boundary("Madrid", mad).geometry.iloc[0]))
    a = mad[(mad.kind == "admin") & (mad.name == "Centro") & (mad.admin_level == "9")]
    rows.append(("Madrid", "LEZ", a.geometry.values[a.to_crs(3035).area.values.argmax()]))
    ci = gpd.read_file(ROOT / "data/raw/boundaries/cities_powiaty.geojson").to_crs(4326)
    nm = [c for c in ci.columns if c != "geometry"][0]
    lez = gpd.read_file(ROOT / "data/raw/boundaries/ctz_zones.geojson").to_crs(4326)
    for city, lname in (("Warszawa", "Warsaw"), ("Kraków", "Kraków")):
        rows.append((city, "city", ci[ci[nm] == city].union_all()))
        rows.append((city, "LEZ", lez[lez.city == lname].union_all()))
    z = gpd.GeoDataFrame(rows, columns=["city", "level", "geometry"], crs=4326)
    z["zone"] = z.city + " " + z.level
    return z


def compare(zones: gpd.GeoDataFrame | None = None) -> pd.DataFrame:
    z = build_zones() if zones is None else zones
    g = ghsl.zone_totals_100(z[["zone", "city", "geometry"]])
    osm = pd.concat([O.zone_metrics(z[z.city == c][["zone", "city", "geometry"]], O.load(c)) for c in z.city.unique()])
    t = z[["zone", "city", "level"]].merge(g.drop(columns="city"), on="zone").merge(osm.drop(columns=["city", "area_km2"]), on="zone")
    return t


def main():
    z = build_zones()
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    z.to_file(ROOT / "data/processed/city_comparison_zones.geojson", driver="GeoJSON")
    t = compare(z)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_excel(OUT / "city_comparison.xlsx", index=False)
    print(t.round(2).T.to_string())
    return t


if __name__ == "__main__":
    main()

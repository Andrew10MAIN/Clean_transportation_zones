"""Urban form of the LEZ and of the whole city from OpenStreetMap: London, Madrid, Warsaw, Kraków.

For each city one Geofabrik snapshot from before the LEZ start (1 January):
  London  greater-london-190101.osm.pbf  (ULEZ, April 2019)
  Madrid  spain-180101.osm.pbf           (Madrid Central, 30 Nov 2018; whole Spain, clipped by bounding box)
  Warsaw  poland-240101.osm.pbf          (LEZ, July 2024)
  Kraków  poland-250101.osm.pbf          (LEZ, January 2026)

Steps
  1. scan(pbf, bbox)       -> data/interim/osm_compare/<city>.parquet : roads, public-transport stops, buildings and
                              administrative boundaries inside the bounding box (one pass over the file)
  2. city_boundary(...)    -> municipality polygon from OSM (Greater London admin_level 5, Madrid admin_level 8)
  3. zone_metrics(zones)   -> road density by class, stops per km², building coverage per zone
Road classes are the same as in 05_spatial_dynamics/data_proc/03_osm_landuse_roads.py.
"""
from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data/interim/osm_compare"
OSM_DIR = ROOT.parent / "01_experimenting/01_data/12_osm_spain_london"

CITIES = {  # pbf, bounding box lon/lat (municipality + margin), admin boundary in OSM
    "London": dict(pbf=OSM_DIR / "greater-london-190101.osm.pbf", bbox=(-0.56, 51.25, 0.37, 51.73), admin=("Greater London", "5")),
    "Madrid": dict(pbf=OSM_DIR / "spain-180101.osm.pbf", bbox=(-3.92, 40.29, -3.49, 40.67), admin=("Madrid", "8")),
    "Warszawa": dict(pbf=OSM_DIR / "poland-240101.osm.pbf", bbox=(20.83, 52.08, 21.29, 52.38), admin=("Warszawa", "8")),
    "Kraków": dict(pbf=OSM_DIR / "poland-250101.osm.pbf", bbox=(19.78, 49.96, 20.23, 50.13), admin=("Kraków", "8")),
}
ROADS = {
    "major": ["motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"],
    "secondary": ["secondary", "secondary_link", "tertiary", "tertiary_link"],
    "minor": ["unclassified", "residential", "living_street", "service"],
}
RD_OF = {v: c for c, vs in ROADS.items() for v in vs}
STOP_MERGE_M = 30   # stops of one kind closer than this are one stop (OSM maps platforms and poles separately)
METRIC_CRS = 3035   # equal-area for areas and lengths in all four cities


def stop_kind(tags) -> str | None:
    """bus / tram / rail-metro stop from node tags (mapping schemes differ between countries, so several tags count)"""
    hw, rw, pt = tags.get("highway"), tags.get("railway"), tags.get("public_transport")
    if rw in ("station", "halt") or tags.get("station") == "subway" or rw == "subway_entrance":
        return "rail_metro"
    if rw == "tram_stop" or (pt in ("platform", "stop_position") and tags.get("tram") == "yes"):
        return "tram"
    if hw == "bus_stop" or (pt in ("platform", "stop_position") and tags.get("bus") == "yes"):
        return "bus"
    return None


class Collector:
    def __init__(self, bbox):
        self.bb = bbox
        self.wkb = osmium.geom.WKBFactory()
        self.rows = []   # (wkb, kind, cls, name, admin_level)

    def _in(self, g) -> bool:
        b = g.bounds
        return b[0] <= self.bb[2] and b[2] >= self.bb[0] and b[1] <= self.bb[3] and b[3] >= self.bb[1]

    def _add(self, wkb, kind, cls, name="", level=""):
        g = shapely.from_wkb(wkb)
        if self._in(g):
            self.rows.append((shapely.to_wkb(g), kind, cls, name, level))

    def node(self, n):
        k = stop_kind(n.tags)
        if k and self.bb[0] <= n.location.lon <= self.bb[2] and self.bb[1] <= n.location.lat <= self.bb[3]:
            self.rows.append((shapely.to_wkb(shapely.Point(n.location.lon, n.location.lat)), "stop", k, n.tags.get("name", ""), ""))

    def way(self, w):
        c = RD_OF.get(w.tags.get("highway"))
        if c is not None:
            try:
                self._add(self.wkb.create_linestring(w), "road", c)
            except Exception:  # noqa: BLE001 - broken way
                pass

    def area(self, a):
        t = a.tags
        try:
            if "building" in t and t.get("building") != "no":
                self._add(self.wkb.create_multipolygon(a), "building", t.get("building"))
            elif t.get("boundary") == "administrative" and t.get("admin_level") in ("4", "5", "6", "7", "8", "9"):
                self._add(self.wkb.create_multipolygon(a), "admin", "", t.get("name", ""), t.get("admin_level"))
        except Exception:  # noqa: BLE001 - broken area
            pass


def scan(city: str, pbf: Path | None = None, force=False) -> Path:
    cfg = CITIES[city]
    pbf = Path(pbf or cfg["pbf"])
    out = INTERIM / f"{city}.parquet"
    if out.exists() and not force:
        return out
    INTERIM.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    col = Collector(cfg["bbox"])
    idx = INTERIM / f"_nodes_{city}.idx"
    fp = (osmium.FileProcessor(str(pbf))
          .with_locations(osmium.index.create_map(f"sparse_file_array,{idx}"))
          .with_areas(osmium.filter.KeyFilter("building", "boundary"))
          .with_filter(osmium.filter.KeyFilter("highway", "railway", "public_transport", "station", "building", "boundary")))
    n = 0
    for o in fp:
        n += 1
        if o.is_node():
            col.node(o)
        elif o.is_way():
            col.way(o)
        elif o.is_area():
            col.area(o)
    pd.DataFrame(col.rows, columns=["wkb", "kind", "cls", "name", "admin_level"]).to_parquet(out)
    idx.unlink(missing_ok=True)
    print(f"{city}: {n} objects scanned, {len(col.rows)} kept, {time.time() - t0:.0f} s", flush=True)
    return out


def load(city: str) -> gpd.GeoDataFrame:
    d = pd.read_parquet(INTERIM / f"{city}.parquet")
    return gpd.GeoDataFrame(d.drop(columns="wkb"), geometry=shapely.from_wkb(d.wkb.values), crs=4326)


def city_boundary(city: str, objs: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
    name, level = CITIES[city]["admin"]
    o = load(city) if objs is None else objs
    a = o[(o.kind == "admin") & (o.name == name) & (o.admin_level == level)]
    if a.empty:
        raise ValueError(f"no admin boundary '{name}' level {level} in the {city} scan")
    g = a.geometry.values[np.argmax(a.to_crs(METRIC_CRS).area.values)]
    return gpd.GeoDataFrame({"zone": [f"{city} city"], "city": [city]}, geometry=[g], crs=4326)


def _merge_stops(pts: gpd.GeoSeries) -> int:
    if pts.empty:
        return 0
    u = shapely.union_all(pts.buffer(STOP_MERGE_M / 2).values)
    return len(shapely.get_parts(u))


def zone_metrics(zones: gpd.GeoDataFrame, objs: gpd.GeoDataFrame) -> pd.DataFrame:
    """zones: columns zone, city, geometry (any CRS). objs: output of load(city)."""
    z = zones.to_crs(METRIC_CRS)
    o = objs.to_crs(METRIC_CRS)
    rows = []
    for _, r in z.iterrows():
        g = shapely.make_valid(r.geometry)
        km2 = g.area / 1e6
        rd = o[o.kind == "road"]
        rd = rd.iloc[shapely.STRtree(rd.geometry.values).query(g, predicate="intersects")]
        ln = shapely.length(shapely.intersection(rd.geometry.values, g)) / 1000
        bl = o[o.kind == "building"]
        bl = bl.iloc[shapely.STRtree(bl.geometry.values).query(g, predicate="intersects")]
        bl_area = shapely.area(shapely.intersection(shapely.make_valid(bl.geometry.values), g)).sum() / 1e6
        st = o[(o.kind == "stop")]
        st = st[st.within(g)]
        stops = {k: _merge_stops(st[st.cls == k].geometry) for k in ("bus", "tram", "rail_metro")}
        row = {"zone": r["zone"], "city": r["city"], "area_km2": km2,
               **{f"road_{c}_km_per_km2": ln[rd.cls.values == c].sum() / km2 for c in ROADS},
               "road_total_km_per_km2": ln.sum() / km2,
               **{f"stops_{k}": v for k, v in stops.items()},
               "stops_total": sum(stops.values()), "stops_per_km2": sum(stops.values()) / km2,
               "osm_building_coverage_pct": 100 * bl_area / km2, "osm_buildings": len(bl)}
        rows.append(row)
    return pd.DataFrame(rows)

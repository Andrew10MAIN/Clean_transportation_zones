# Clean Transport Zones and NO₂ / NOx / NO concentrations in Poland – repository

Difference-in-differences evaluation of the Clean Transport Zones (CTZ, *Strefa Czystego Transportu*)
of **Warsaw** (treated from 2025-03) and **Kraków** (treated from 2026-03) at GIOŚ **traffic** air-quality stations.

## Structure

```
02_repo/
├── 01_data/
│   ├── panel.parquet                       38 regions × 15 quarterly periods (2023-03 … 2026-09)
│   ├── dictionary.xlsx                     variable dictionary + file list
│   ├── regions.geojson                     38 analysis regions (5 treated, 33 control) with GIOŚ station type
│   ├── active_air_stations.geojson         38 GIOŚ air-quality stations (traffic / background / industrial)
│   ├── clean_transportation_zones.geojson  CTZ boundaries (Warsaw, Kraków)
│   └── boundaries/                         voivodeships, municipal boundaries, main roads around the CTZs (maps only)
└── 02_modelling/
    └── did_models.ipynb                    models, figures, maps and result tables
```

Outputs of `did_models.ipynb` go to `03_presentation/01_materials/`:
`02_parallel_trends/`, `03_time_outcomes/`, `04_maps/`, `05_main_results/` (`main_results.xlsx`, `main_results_ATT.jpg`).

## Model sample

* **Traffic stations only** (`station_type == "traffic"`): 13 regions – 3 treated (Warsaw Al. Niepodległości; Kraków
  Al. Krasińskiego and ul. Kamieńskiego) and 10 controls (Wrocław, Bydgoszcz, Toruń, Łódź, Rzeszów, Białystok, Kielce,
  Częstochowa, Bielsko-Biała, Koszalin).
* **Periods:** one month per quarter (March, June, September, December), **2024-03 … 2026-09** (11 periods; the sample starts
  after the relocation of the Kraków ul. Kamieńskiego station in early 2024).
* The other 25 regions (background / industrial stations) are kept in the data for robustness checks.

## Data

* **Unit:** region around a GIOŚ station (Census 2021 250 m grid cells assigned to the nearest station within 7.5 km;
  regions of stations inside a CTZ are clipped to the zone).
* **Outcomes:** monthly means of 1-hour NO₂, NOx and NO concentrations (GIOŚ); models use ln NO₂, ln NOx and ln NO.
* **Covariates:** OSM land use of the region (building, road, parking, green, industrial shares; yearly) and mean monthly
  temperature (Meteostat / IMGW synoptic stations); Census 2021 population density (descriptive, time-invariant).
* **Treatment:** direct only – region's station lies inside a CTZ (`treated`); `treated_allready` = 1 from the first
  period of the year the zone became binding.

## Models

| Model | Description | Inference |
|---|---|---|
| `TWFE_DID_quarter` | two-way fixed effects DiD (region + period FE, covariates) | cluster-robust SE by region; exact randomization inference (858 assignments) |
| `Synthetic_DiD` | synthetic difference-in-differences (Arkhangelsky et al. 2021) per adoption cohort | placebo SE; exact randomization inference |

## Reproduce

Run `02_modelling/did_models.ipynb` (Python ≥ 3.10; geopandas, statsmodels, scipy, matplotlib, pyarrow, openpyxl –
missing packages are installed by the first cell). The data set is produced from the experimenting stage by
`01_experimenting/prepare_traffic_control_regions.ipynb` (3 additional traffic-station control regions) and
`01_experimenting/prepare_repo_data.ipynb`.

## Sources

GIOŚ (air quality), OpenStreetMap contributors (land use, roads, municipal boundaries; ODbL; Geofabrik extracts),
Meteostat and IMGW-PIB (temperature), Statistics Poland – Census 2021 (population grid),
PRG GUGiK via github.com/ppatrzyk/polska-geojson (voivodeships, MIT), City of Warsaw / ZTP Kraków (CTZ boundaries).

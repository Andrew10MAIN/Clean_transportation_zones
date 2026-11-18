# Clean Transport Zones and NOx / NO concentrations in Poland – repository

Difference-in-differences evaluation of the Clean Transport Zones (CTZ, *Strefa Czystego Transportu*)
of **Warsaw** (treated from 2025-03) and **Kraków** (treated from 2026-03).

## Structure

```
02_repo/
├── 01_data/
│   ├── panel.parquet                       35 regions × 15 quarterly periods (2023-03 … 2026-09)
│   ├── dictionary.xlsx                     variable dictionary + file list
│   ├── regions.geojson                     35 analysis regions (5 treated, 30 control)
│   ├── active_air_stations.geojson         35 GIOŚ air-quality stations used
│   ├── clean_transportation_zones.geojson  CTZ boundaries (Warsaw, Kraków)
│   └── boundaries/                         voivodeships + municipal boundaries (maps only)
└── 02_modelling/
    └── did_models.ipynb                    models, figures, maps and result tables
```

Outputs of `did_models.ipynb` go to `03_presentation/01_materials/`:
`02_parallel_trends/`, `03_time_outcomes/`, `04_maps/`, `05_main_results/` (`main_results.xlsx`, `main_results_ATT.jpg`).

## Data

* **Unit:** region around a GIOŚ station (Census 2021 250 m grid cells assigned to the nearest station within 7.5 km;
  regions of stations inside a CTZ are clipped to the zone).
* **Periods:** one month per quarter (March, June, September, December), 2023-03 … 2026-09 (December 2026 not yet available).
* **Outcomes:** monthly means of 1-hour NO₂, NOx and NO concentrations (GIOŚ); models use ln NO₂, ln NOx and ln NO.
* **Covariates:** OSM land use (building, road, parking, green, industrial shares; yearly), Meteostat temperature,
  Census 2021 population density.
* **Treatment:** direct only – region's station lies inside a CTZ (`treated`); `treated_allready` = 1 from the first
  period of the year the zone became binding.

## Models

| Model | Description |
|---|---|
| `TWFE_DID_quarter` | two-way fixed effects DiD (region + period FE, covariates), cluster-robust SE by region |
| `Synthetic_DiD` | synthetic difference-in-differences (Arkhangelsky et al. 2021) per adoption cohort, placebo inference |

## Reproduce

Run `02_modelling/did_models.ipynb` (Python ≥ 3.10; geopandas, statsmodels, scipy, matplotlib, pyarrow, openpyxl –
missing packages are installed by the first cell). The data set itself is produced from the experimenting stage by
`01_experimenting/prepare_repo_data.ipynb`.

## Sources

GIOŚ (air quality), OpenStreetMap contributors (land use, municipal boundaries; ODbL), Meteostat (temperature),
Statistics Poland – Census 2021 (population grid), PRG GUGiK via github.com/ppatrzyk/polska-geojson (voivodeships, MIT),
City of Warsaw / ZTP Kraków (CTZ boundaries).

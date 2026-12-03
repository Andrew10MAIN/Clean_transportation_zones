# 06_triple_study – replication code

City-level synthetic control / synthetic DiD for the Clean Transport Zones of **Warsaw** (from 2025) and **Kraków**
(from 2026) on three NO₂ sources, with the same pool of control cities:

| source | treated | controls |
|---|---|---|
| traffic stations (NO₂; NOx, NO as supplement) | Kraków (mean of 2 stations), Warsaw (Al. Niepodległości) | traffic stations of 14 cities (8 capitals + 6 smaller cities) |
| background stations (NO₂) | Kraków (ul. Bujaka, inside the CTZ) | background stations of 15 voivodeship capitals |
| satellite TROPOMI NO₂ column | Warsaw CTZ, Kraków CTZ | city-centre areas of 22 cities, size-matched (36.5 km² for Warsaw, 196 km² for Kraków) |

Steps
1. `01_download_satellite.ipynb` – areas (`triple/areas.py`) and monthly satellite NO₂ + ERA5-Land weather
   (`triple/gee_city.py`), kernel *Python (.venv war_spillovers)*.
2. station panel and models – scripts added in `triple/` (results to `03_presentation/03_materials_tripple_study`).

Run order: `01_download_satellite.ipynb` → `python triple/stations.py` → `python -m triple.run_study`
(results: `03_presentation/03_materials_tripple_study`: results_triple_study.xlsx, summary_NO2_three_sources.png,
gaps_traffic_NO2.png, gaps_background_NO2.png, gaps_satellite_NO2.png).

# Group 16 · WP3 code

Predicts next year's serious crashes (killed or seriously injured, KSI) per 250 × 250 m zone in Madrid.

## Run

```bash
pip install -r requirements.txt
python src/features.py         # builds data/zone_year.csv from data/2019.csv … 2026.csv
python src/check_features.py   # signal of each feature on validation (2024) and test (2025)
python src/models.py           # candidate models compared on validation (2024)
python src/models.py --test    # once a model is chosen: test year (2025) vs the WP1 baseline
```

## Data

- `data/2019.csv` … `2026.csv`: "Accidentes de tráfico", datos.madrid.es (CC BY 4.0). Column description in the PDF next to them.
- `data/zone_year.csv`: one row per zone and year. Features use only crashes up to 31 December of `year`; the target is the year after.

## Features

| Group | Columns |
|---|---|
| Volume | `crashes_1y`, `crashes_3y`, `ksi_1y`, `ksi_3y` |
| Trend | `trend`: crashes this year minus last year |
| Neighbours | `nbr_crashes_3y`, `nbr_ksi_3y`: the 8 surrounding zones |
| Mix | `*_share`: share of crashes over 3 years with motorbikes, bikes/scooters, pedestrians, junctions, highways, night, weekend, alcohol/drugs |
| Place | `district` |
| Target | `target_ksi_next`: KSI crashes in the zone next year |

Split by `year`: train 2021–2022, validation 2023, test 2024 (target 2025, the WP1 baseline year), extra 2025 (target Jan–Sep 2026).
Today's hot-spot list is `crashes_1y`: its top 100 zones catch 18.7% of 2025's KSI crashes.

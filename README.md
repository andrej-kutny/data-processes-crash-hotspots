# Where and when to act on road crashes in Madrid · Group 16

Supporting code for the final deliverable (UPM, Data Processes). It ranks Madrid's 250 × 250 m zones by expected
serious crashes (someone killed or seriously injured, **KSI**) over the next year, and picks the hours of the week
when patrols in those zones cover most serious crashes.

**KPI (WP1):** share of next year's KSI crashes inside the 100 top-ranked zones.
**Baseline (WP1):** today's list, the 100 zones with most crashes last year: **18.7%** of 2025's KSI crashes.

## Run

```bash
pip install -r requirements.txt
./run_all.sh          # one entry point: pulls missing data, then the whole pipeline (~15 min); printouts in results/<step>.txt
```

On a fresh clone the first step downloads what git does not hold (~1.3 GB: OpenStreetMap snapshots and traffic
sensor months). Everything else is in the repo. The period is set once in `src/fetch.py` (`CRASH_YEARS`, `YEARS`,
`SENSOR_MONTHS`); nothing outside it is downloaded. `data/raw/MANIFEST.csv` records the URL and sha256 of every raw
file we used: if a source has been revised since, `fetch.py` prints a warning when it downloads the file again.

| CRISP-DM phase | Script | What it does |
|---|---|---|
| Data collection | `src/fetch.py` | Every raw file the pipeline needs, downloaded only if missing, logged in `raw/MANIFEST.csv` |
| Data understanding | `src/check_features.py` | Signal of each crash feature; severity lift of each crash mix; **leakage check** (features rebuilt from crashes up to 31 Dec must match) |
| Data preparation | `src/features.py` | Crash files → one row per crash → `processed/zone_year.csv` (zone × year features + next-year target) |
| | `src/sources.py` | Traffic (2019 map and sensors in October of each year), signalised junctions, OpenStreetMap → `processed/zone_context.csv` (per zone and year, no look-ahead) |
| Modelling | `src/tune.py` | Hyperparameters and feature selection **on the tuning years only** → `processed/model.json` |
| | `src/models.py` | 11 candidates (baselines, linear, logistic, naive Bayes, tree, tuned forest, tuned boosting, Poisson) over 4 years |
| Evaluation | `src/evaluate.py` | Chosen model vs today's list every year: observed difference, 90% range, business translation → `processed/results.json` |
| | `src/explain.py` | Effect of each feature group, stability across refits, zones the model moves and why |
| | `src/when.py` | Time windows for patrols; does weather help (day by day and hour by hour)? |
| | `src/claims.py` | Claims made while writing the memo, checked on the data: weekly counts, night, zone turnover, rain and severity, one station vs many, weather changes, weather-specific zone lists |
| | `src/weekly_model.py` | Alexander's weekly model: the top zones refreshed every Monday vs today's yearly list (`python src/weekly_model.py 6` = data 6 weeks late, as in practice) |
| Deployment (prototype) | `src/score.py` | The list for the next 12 months from the latest data, with patrol windows → `processed/list_<yyyy-mm>.csv` and a map (`.html`) |

`src/common.py` holds what the modelling scripts share (table, KPI, folds, chosen model).

### Run one part

Every script runs on its own from the repo root: `python src/<script>.py`. The processed tables and the chosen model
(`data/processed/`) are in git, so a fresh clone can run any step below without the earlier ones; a missing raw file
is downloaded on the spot. Re-run an earlier step only to rebuild what it writes.

| Part | Command | Needs | Writes / prints |
|---|---|---|---|
| Pull data only | `python src/fetch.py` | – | `data/raw/`, `MANIFEST.csv` |
| Rebuild features | `python src/features.py` then `python src/sources.py` | raw data | `zone_year.csv`, `zone_context.csv` |
| Re-tune the model | `python src/tune.py` (~10 min) | `zone_year`, `zone_context` | `model.json` |
| Compare models | `python src/models.py` | `model.json` | 11 candidates, list-size curve |
| Evaluate vs today's list | `python src/evaluate.py` | `model.json` | `results.json` |
| Explain the model | `python src/explain.py` | `model.json` | group effects, zones moved |
| Patrol time windows, weather | `python src/when.py` | `zone_year`, weather | windows, weather tests |
| Weekly report (weekly list vs yearly list) | `python src/weekly_model.py` or `python src/weekly_model.py 6` (data 6 weeks late) | crash files | weekly share of KSI crashes for 20 and 100 zones a week |
| Team claims | `python src/claims.py` | `model.json`; downloads Jan/Apr/Jul 2024 sensors (~280 MB) for §8 | eight checks |
| Live list and map | `python src/score.py` | `model.json`, `zone_context` | `list_<yyyy-mm>.csv` and `.html` |
| WP3 deck numbers | `python src/wp3/models.py`, `evaluate_test.py`, `compare_uncertainty.py`, `explain.py` | `zone_year` | as in the WP3 deck |

Add `-W ignore` to hide library warnings, as `run_all.sh` does.

**New monthly crash data.** `fetch.py` never replaces a file it already has. To refresh the live list: delete
`data/raw/crashes/<current year>.csv`, then run `python src/fetch.py --refresh-weather`, `features.py`, `sources.py`
and `score.py`. The model is not re-tuned; do that once a year with `tune.py`.
`src/wp3/` keeps the scripts exactly as used for the WP3 deck (paths updated only), so those numbers stay reproducible.

## Validation design

Rolling origin: each feature year is ranked by a model trained on earlier feature years only.

| Feature year (data to 31 Dec) | Predicts crashes of | Role |
|---|---|---|
| 2021 | 2022 | training only |
| 2022 | 2023 | **tuning**: every choice (alpha, feature groups, tree settings, model family) |
| 2023 | 2024 | **tuning** |
| 2024 | 2025 | held out: WP1 test year |
| 2025 | Jan–Sep 2026 | held out: latest data |

Choices use Poisson deviance over all ~3,900 zones, not the top-100 count, where one crash is 0.2 points.
Decision rule fixed before looking: keep the Poisson regression unless a tree model lowers deviance by more than 1%.

## Data

`raw/` holds files as downloaded, one folder per source (as in the WP2 raw layer). `processed/` is rebuilt by the scripts.

| Path | What | Source |
|---|---|---|
| `raw/crashes/2019.csv` … `2026.csv` | "Accidentes de tráfico", one row per person in a crash (2026: Jan–Sep); column description in the PDF next to them | datos.madrid.es, dataset 300228 (CC BY 4.0) |
| `raw/traffic/imd_2019.kml` | Average daily traffic per measured street segment, 2019 (last full pre-COVID year) | datos.madrid.es, dataset 203962 |
| `raw/traffic/sensors/MM-YYYY.zip` | 15-minute counts per traffic sensor, October 2021 … 2026 (~90 MB each, not in git); Jan/Apr/Jul 2024 for the one-month check in `claims.py` | datos.madrid.es, dataset 208627 |
| `raw/traffic/sensors/location_MM-YYYY.csv` | Position of each sensor that month | datos.madrid.es, dataset 202468 |
| `processed/sensors_months_10.csv` | Mean vehicles/hour per sensor, year and month, with its zone (cache of the zips) | `sources.py` |
| `raw/junctions/cruces_2026-11.csv` | Signalised junctions with installation date | datos.madrid.es, dataset 300275 |
| `raw/weather/hourly_2019-2026.csv` | Hourly Madrid weather | Open-Meteo archive (ERA5, CC BY 4.0) |
| `raw/osm/madrid-YY0101.osm.pbf` | OpenStreetMap, Comunidad de Madrid, 1 Jan 2022 … 2026 (not in git) | Geofabrik (ODbL) |
| `raw/MANIFEST.csv` | URL, size, sha256 and date of every raw file | `fetch.py` |
| `processed/zone_year.csv` | One row per zone and feature year | `features.py` |
| `processed/zone_context.csv` | Traffic, junctions and OpenStreetMap per zone and year | `sources.py` |
| `processed/model.json` | Chosen model and the tuned settings of each family | `tune.py` |
| `processed/results.json` | Year-by-year results, test-year detail, value scenarios | `evaluate.py` |
| `processed/list_<yyyy-mm>.csv/.html` | Ranked zones for the next 12 months, and map of the top 100 | `score.py` |

## Data dictionary (`zone_year` + `zone_context`)

| Group | Column | Meaning |
|---|---|---|
| Key | `zx`, `zy` | Zone: `floor(UTM x / 250)`, `floor(UTM y / 250)` (ETRS89 / UTM 30N) |
| | `year` | Feature year: features use only data known on 31 Dec of `year` |
| Target | `target_ksi_next` | KSI crashes (`cod_lesividad` 3 or 4; one crash = one `num_expediente`) in the zone in `year + 1` |
| Volume | `crashes_1y`, `crashes_3y` | Crashes in the zone, last year / last 3 years. `crashes_1y` is today's list |
| | `ksi_1y`, `ksi_3y` | KSI crashes, last year / last 3 years |
| Trend | `trend` | Crashes this year minus last year |
| Neighbours | `nbr_crashes_3y`, `nbr_ksi_3y` | The same 3-year counts in the 8 surrounding zones |
| Mix | `pedestrian_share`, `motorbike_share`, `bike_scooter_share`, `night_share` (before 07:00), `weekend_share`, `junction_share`, `highway_share`, `alcohol_drugs_share` | Share of the zone's crashes over 3 years with that trait |
| Place | `district` | Most common district of the zone's crashes so far |
| Traffic | `traffic_sum`, `traffic_max`, `traffic_points` | Vehicles/day (2019) summed and max over measured segments in the zone; number of segments |
| | `nbr_traffic_sum` | Vehicles/day in the 8 surrounding zones |
| Sensor traffic | `sensor_traffic`, `sensors`, `nbr_sensor_traffic` | Vehicles/hour in October of `year`, summed over the zone's sensors; number of sensors; the same in the 8 surrounding zones |
| Junctions | `signals` | Signalised junctions installed by 31 Dec of `year` |
| OpenStreetMap | `road_m_fast`, `road_m_main`, `road_m_local`, `road_m_pedestrian` | Metres of motorway/trunk, primary/secondary, tertiary/residential, pedestrian street |
| | `crossings`, `bus_stops`, `schools`, `bars`, `metro_entrances` | Points mapped in the zone |

Zones with no crash in the past 3 years are not ranked; they hold ~1% of next year's KSI crashes, which still count in the KPI's denominator.

See [FINDINGS.md](FINDINGS.md) for what worked, what did not, every change to the data, and data that would help.

## Known limitations

- Crash files are the versions published in 2026: the police revise them for ~6 months, so early-year features include a few corrections that were not known on 31 Dec.
- Yearly traffic maps (IMD) stop in 2020 (2019 used); sensors cover main roads only (43% of ranked zones have one) and one month a year. Junctions are today's list, so junctions removed in earlier years are missing.
- OpenStreetMap completeness grows over time (mapped crossings: 36k in 2022, 58k in 2026), partly mapping effort rather than new streets.
- Weather is city-wide (one grid point); in production it would come from AEMET forecasts.

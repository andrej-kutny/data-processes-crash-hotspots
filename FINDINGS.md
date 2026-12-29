# Findings, data log and open questions

What we tried, what worked, what did not, every change to the data, and the data that would help.
Each number comes from a script; the printout is in `results/<script>.txt` after `./run_all.sh`.

## 1. Bottom line

- **Where:** the model ranks Madrid's 250 m zones as well as today's list (the 100 zones with most crashes last
  year), not better. Over four years it caught 337 KSI crashes in its top 100, today's list 331: +6, 90% range
  −1.1 to +1.6 points. On the two years never used to choose anything, it caught 1 fewer. (`evaluate.py`)
- **When:** every two-hour slot of the week is ranked by crashes in the past 3 years (`slots_<yyyy-mm>.csv`),
  recomputed every year: the windows for year Y+1 come from crashes of Y−2 … Y only. The slots
  at or above p33, i.e. all but the quietest third of the week (56 slots: Mon–Fri from 08h to midnight, Mon to 22h; Sat–Sun 10h to midnight and
  00–02h; left out: nights and early mornings), held 82–85% of next year's KSI crashes in every year tested, against
  67% by chance (1.2–1.3×). The busiest quarter alone (p75, 21 slots) held 34–40% against 25% (1.4–1.6×): fewer hours,
  more concentrated. This is the part that works. (`when.py`, `plots.py`)
- **Weather, weekly lists, weather-specific lists:** none of them improve on the above. (`claims.py`, `weekly_model.py`)
- **Prediction delivered:** `score.py` ranks every zone for Oct 2026 – Sep 2027 from data to 30 Sep 2026:
  `data/processed/list_2026-09.csv` and a map (`.html`). Its top 100 expects 94 KSI crashes; 32 of them are not on today's list.

## 2. What worked and what did not

| Idea | Result | Evidence |
|---|---|---|
| Poisson regression on crash history (volume, trend, neighbours, mix) | Ties today's list on the KPI; ahead at every other list size from 10 to 1000 zones (+2% to +16% more KSI crashes over four years). The 100 is the weakest point by chance: one year's difference swings −4 to +24 across sizes, and at 100 two years are exactly 0. The size was fixed by WP1, not picked here | `evaluate.py`, `models.py` |
| Tree models (random forest, boosting), tuned | Not better than Poisson on the tuning years (needed >1% lower deviance) | `tune.py` |
| District | Dropped by feature selection | `tune.py` |
| OpenStreetMap (road length by type, crossings, bus stops, schools, bars, metro) | Dropped by feature selection | `tune.py` |
| 2019 traffic map + signalised junctions | Replaced by sensor traffic in selection (the two are nearly equivalent: deviance 0.4681 vs 0.4684 without either) | `tune.py` |
| Sensor traffic, October of each year | Kept; group effect ×1.3–1.5, driven by the number of sensors (big junctions) more than by volume. Busy is not dangerous in itself (H3) | `explain.py` |
| Time windows for patrols: all 84 slots ranked, windows = slots at or above p33 of crashes per slot (`when.Q`) | Works: 82–85% of KSI crashes in 67% of the hours (56 slots), every year. Leaving out the quietest third (mostly 00–08h) loses only 15–18% of KSI crashes | `when.py` |
| How many windows | Any cut is a patrol-hours budget; p33 is the default, the full ranking is published (`slots_<yyyy-mm>.csv`) so the city can pick another, and `when.Q` changes it in one place. Tighter cuts concentrate more: p75 (21 slots) 34–40% of KSI crashes in 25% of the hours. Out of sample, each of the 28 busiest slots catches ~1.5× an average slot's KSI crashes; slots 29–35 ~1.2×, 36–42 ~1.0×, beyond that less. So up to ~30 slots (60 h a week, ~half of KSI crashes) concentrate patrols; more hours add coverage but no concentration | `plots.py` (`time_windows_curve.png`) |
| History behind the windows: previous year only vs previous 3 years | Same result (80–86% vs 82–85% of KSI crashes at p33); 3 years kept, as the larger counts keep slots near the cut from swapping in and out, and it matches the zone model's 3-year features | `when.py` |
| Per-zone time windows (each listed zone its own slots, smoothed towards the city) | Worse than the city-wide windows in every year at p33 (73–81% vs 82–85% of KSI crashes in today's top-100 zones); at p75 mixed (better in 2 years, not in the other 2) | `when.py` |
| Weather today, day by day | Explains ≤3% of daily KSI variation; nothing consistent across years | `when.py` |
| Weather of the last 7/14 days | Worse than weather today | `when.py` |
| Weather *change* vs the last 7 days (temperature ±2–5 °C and >5 °C, humidity jump, first rain after 7 dry days, snow) | No gain; first rain borderline for KSI (×1.16, 90% range 1.00–1.34, 86 days) | `claims.py` §6 |
| Weather-specific zone list ("which zones are dangerous when it rains / the weather changes") | No: on rainy days a rain list catches 14.5% vs 13.5% for today's list (+4 of 386 crashes); on first-rain and temperature-change days it is equal or worse | `claims.py` §7 |
| Weather by the hour, against the same hour, weekday and month (`results/plots/weather_*.png`) | Rain ≥1 mm/h: crashes ×1.20, KSI ×1.01 (0.79–1.22). Light rain: ×1.06 / ×0.91. Visibility 1–10 km (METAR): crashes ×1.07–1.15; under 1 km ×0.97 (242 hours); KSI ×0.87–1.02, never higher (5–10 km slightly lower: ×0.89, 0.77–0.98). Temperature: KSI flat from 0 to 35 °C; >35 °C ×0.83 (0.69–0.98). Snow: 87 hours, 41 of them Filomena; nothing measurable. More crashes, not more serious ones | `plots.py` |
| Per-zone rain share in the yearly model (Alexander) | +4 crashes over four years but no gain in deviance: noise | `claims.py` §7 |
| Weekly model refreshed every Monday (Alexander) | 100 zones a week: 16.8% vs 17.9% for today's yearly list; 20 zones a week: 6.2% vs 5.7%. Same with data 6 weeks late | `weekly_model.py` |

**Claims checked** (`claims.py`): ~10 KSI crashes a week, 99% in different zones (true). Most KSI crashes at night
(false: 27% in 21–07h; a night crash is more often serious, 3.1 vs 2.4 per 100). Zones change from year to year
(true: 17–28% of zones with a KSI crash have one again). Rain changes the number of crashes, not of KSI crashes
(true: ×1.19 crashes, ×0.93 KSI per rainy hour; a crash in the rain is less often serious, ×0.71). Weather is the
same across Madrid (true: two districts report the same weather in the same hour 95% of the time).

**Figures** for the deck: `results/plots/` (`plots.py`, last step of `run_all.sh`; list in the README). Accuracy
plots use today's list as the baseline.

## 3. Data log

| Source | What we use | Changes and caveats |
|---|---|---|
| Crashes, datos.madrid.es 300228 (2019 – Sep 2026) | One row per crash (`num_expediente`); KSI = anyone with `cod_lesividad` 3 or 4; zone from UTM | 2026 file uses decimal commas (handled). Crashes without coordinates are dropped: 0 in 2024, 2 in 2025 (472 → 470 KSI crashes, the WP1 denominator). Files are the 2026 versions: police revise them for ~6 months. 2020 (COVID) only enters 3-year windows. |
| Police-reported weather per crash (same files) | Rain vs dry, for severity and the station check | 13% blank, NULL or unknown, and 153 snow/hail crashes, left out. |
| Traffic map IMD 2019, datos.madrid.es 203962 | Vehicles/day per segment | Last pre-COVID year; the map stops in 2020. Main roads only. |
| Traffic sensors, datos.madrid.es 208627 + locations 202468 | Mean vehicles/hour per sensor, October of each year 2021–2026, valid readings only (`error = N`) | Alexander's October summary is reproduced exactly (22,618 sensor-years, same means and counts). Fixed: he placed every year with the 2026 location file; 192 sensor-years were in a different zone then, and 139 sensors removed before 2026 were missing. Now each year uses its own October location file. 43% of ranked zones have a sensor. |
| Signalised junctions, datos.madrid.es 300275 | Junctions installed by 31 Dec of each year | Today's list only: junctions removed earlier are missing. |
| OpenStreetMap, Geofabrik | Snapshot of 1 Jan of the next year, per feature year; 1 Jan 2026 for the live list | Completeness grows with mapping effort (crossings 36k in 2022, 58k in 2026). Year to year, road length barely moves (per-zone correlation ≥ 0.95, totals ±3%), while mapped points jump with mapping campaigns (crossings +5% to +23% a year, bus stops +18% in 2025, schools −11% in 2024): 25–41% of zones change in some column each year, mostly mapping effort. The live list used a 10 Dec 2026 snapshot before; Geofabrik keeps only 1 January files long-term (Oct 2026 is there today, Jul 2026 already gone), so it now uses 1 Jan 2026. 1 Jan → 10 Dec 2026 changes as much as a normal year (31% of zones; crossings +6%), and OpenStreetMap is not in the chosen model, so the list is unaffected. |
| Weather, Open-Meteo archive (ERA5) | Hourly, one grid point for Madrid | Agrees with police reports 92% of hours. No visibility field. Snow = `snowfall > 0` (87 hours since 2019, half of them storm Filomena, Jan 2021); precipitation at ≤0 °C is only 20 hours, too few for a "rain vs snow" split by temperature. |
| Visibility, METAR Madrid-Barajas (LEMD), Iowa Environmental Mesonet | Lowest report of each hour, plots only | Airport, 12 km from the centre; capped at 10 km (92% of hours). Under 1 km: 242 hours since 2019. Not in the model. |

Leakage check: features of every year are rebuilt from crashes up to 31 Dec only and compared (`check_features.py`).

**Why one month of traffic, and why October.** The sensor history is published as one file per month (~90 MB
zipped, ~750 MB unzipped); a full year for six years would be ~6.5 GB. One month per year keeps the download at
~0.5 GB. October is a normal working month (no summer or Christmas), and October of year t is known before 31 Dec t,
so it fits the feature year. The check in `claims.py` §8 shows one month is representative: per zone, October 2024
correlates 0.94–0.95 with January, April and July 2024 (sensor ranks 0.95–0.96). Months differ in level (0.84–0.96× of
October), not in which zones are busy, and the model always compares October with October. `SENSOR_MONTHS` in
`fetch.py` takes more months if wanted; `sources.py` averages them.

**Reproducibility.** `run_all.sh` starts with `fetch.py`, which downloads any missing raw file for the period set in it
and records URL, size and sha256 in `data/raw/MANIFEST.csv`. Re-downloading on 12 Dec 2026 gave the same content for
the crash files, sensor locations and weather we used (the crash files differ only in line endings, which the hash
ignores). OpenStreetMap snapshots and sensor zips (~1 GB) are not in git; `fetch.py` pulls them again.

## 4. Corrections to earlier deliverables

- **WP3 −0.2 points:** that was the median of resampled differences. The observed WP3 result was 83 vs 88, −1.1 points.
- **Bootstrap:** re-ranking the zones inside each resample does not centre on the observed difference (Alexander
  found this). Lists are now held fixed and only the zones' crashes are resampled.
- **Hard-coded totals (553, 470):** these are the KSI crashes of 2024 and 2025 with coordinates (`num_expediente`
  with anyone coded 3 or 4). They are now computed from the crash files everywhere (`common.TOTAL`, `wp3/models.py`),
  so they follow any revision of the data.
- **Weekly model promised on the WP3 cover:** ~10 KSI crashes a week are too few to rank 3,900 zones; tested and
  replaced by a yearly list plus weekly time windows.
- **"Traffic data stop in 2020":** only the yearly map does; the 15-minute sensor history is published every month.

## 5. Data that would help

In order of expected value:

1. **Patrol logs (Policía Municipal):** where and when patrols were. Without them we cannot measure prevention, only
   coverage. Needed for the pilot in any case.
2. **Exposure on every street:** sensors cover main roads in 43% of zones. Pedestrian and bike counts (e.g. BiciMAD
   trips, EMT open data) and commercial floating-car data would give a rate per vehicle or person, not per zone.
3. **Speed:** sensor files have mean speed only on the M-30 / Calle 30 (urban sensors report 0). OpenStreetMap
   `maxspeed` and `lanes` tags are available and not yet used.
4. **Severity follow-up:** police code KSI at the scene; hospital (30-day) records would correct misclassified cases.
5. **Forecasts:** AEMET forecasts would be needed for any live use of weather, though section 2 suggests weather
   would not change the list. Visibility (METAR) is now in the plots and shows no KSI effect.
6. **Check:** whether crashes inside the Calle 30 tunnels are in the city crash file; Calle 30 publishes its own
   incident history (datos.madrid.es 300201).

## 6. Alexander's work: kept, replaced, dropped

| Work | Status |
|---|---|
| Fixed-list bootstrap (`evaluate_test.py`, `compare_uncertainty.py`) | Method adopted in `evaluate.py`; scripts dropped (they repeated `evaluate.py`) |
| Weekly model (`weekly_model.py`) | Kept as is, paths updated. Its weekly features stay separate: a different unit (zone-week) |
| October traffic (`resumen_trafico_mes.py`, `traffic_experiment.py`, `traffic_points_oct.csv`) | Rebuilt from the raw files in `sources.py` with yearly sensor positions; now a feature group that selection kept |
| Rain share per zone (`weather_rain_test.py`) | Re-tested on the chosen model in `claims.py` §7; not kept |
| Tuning and ablation (`cv_experiments.py`) | Same conclusions as `tune.py` (Poisson alpha 0.01; volume does nearly all the work); dropped as duplicate |
| Old copies of `features.py`, `models.py`, `explain.py`, `check_features.py` | Dropped: older than the repo versions |
| Explainability (`src/wp3/explain.py`) and the WP3 scripts | Kept in `src/wp3/` so the WP3 deck numbers stay reproducible |

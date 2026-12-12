"""Shared by the modelling scripts: the zone-year table, the KPI, the validation folds and the chosen model.

Validation is rolling-origin: to score feature year Y, a model is trained on all feature years before Y.
  TUNE   = feature years 2022, 2023 (crashes of 2023, 2024): every modelling choice is made here.
  REPORT = feature years 2024, 2025 (crashes of 2025 = WP1 test year, and Jan-Sep 2026): reported, never used to choose.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import COUNTS, DATA, OSM, design, load_crashes, with_context

TOP = 100  # WP1 KPI: share of next year's KSI crashes inside the 100 top-ranked zones
TUNE, REPORT = [2022, 2023], [2024, 2025]
YEARS = TUNE + REPORT
MODEL_FILE = DATA / "processed" / "model.json"
label = lambda yr: f"{yr + 1}" + (" Jan-Sep" if yr == 2025 else "")  # feature year -> crash year it predicts

t = with_context(pd.read_csv(DATA / "processed" / "zone_year.csv"))
X, y = design(t), t.target_ksi_next.values
crashes = load_crashes()
TOTAL = crashes[crashes.ksi].groupby("year").size()  # all KSI crashes in a year, also the ~1% outside ranked zones

GROUPS = {
    "volume": ["crashes_1y", "crashes_3y", "ksi_1y", "ksi_3y"],
    "trend": ["trend"],
    "neighbours": ["nbr_crashes_3y", "nbr_ksi_3y"],
    "mix": [c for c in X if c.endswith("_share")],
    "district": [c for c in X if c.startswith("district_")],
    "traffic + junctions": ["traffic_sum", "traffic_max", "traffic_points", "nbr_traffic_sum", "signals"],
    "OpenStreetMap": OSM,
    "sensor traffic": ["sensor_traffic", "nbr_sensor_traffic", "sensors"],  # October of each year (sources.py)
}
FROM_CRASH_RECORDS = ["volume", "trend", "neighbours", "mix", "district"]
WP3 = sum((GROUPS[g] for g in FROM_CRASH_RECORDS), [])  # the 36 columns of the WP3 deck


def poisson(alpha):
    return make_pipeline(StandardScaler(), PoissonRegressor(alpha=alpha, max_iter=3000))


def rows(yr):
    return (t.year == yr).values


def caught(score, yr, k=TOP):
    """KSI crashes of year yr+1 inside the k zones with the highest score in feature year yr."""
    r = rows(yr)
    return int(y[r][np.argsort(-np.asarray(score)[r], kind="stable")[:k]].sum())


def fit_predict(model, cols, years=YEARS):
    """Rolling origin: {feature year: predictions for every row}, each from a model trained on earlier years only."""
    out = {}
    for yr in years:
        tr = (t.year < yr).values
        model.fit(X.loc[tr, cols], y[tr])
        out[yr] = model.predict(X[cols])
    return out


def make(spec):
    """Model object from a model.json entry."""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    p = spec["params"]
    return {"poisson": lambda: poisson(p["alpha"]),
            "random_forest": lambda: RandomForestRegressor(300, criterion="poisson", n_jobs=-1, random_state=0, **p),
            "gradient_boosting": lambda: HistGradientBoostingRegressor(loss="poisson", l2_regularization=1.0, random_state=0, **p),
            }[spec["family"]]()


def chosen(which="chosen"):
    """(model, columns, spec) as picked by tune.py; which = chosen | poisson | random_forest | gradient_boosting."""
    spec = json.loads(MODEL_FILE.read_text())[which]
    return make(spec), spec["columns"], spec


def shares_table(results, years=YEARS):
    """results: {name: {feature year: KSI caught}} -> printable table of shares, total caught and years ahead of today's list."""
    df = pd.DataFrame(results).T[years]
    out = df.div(TOTAL[[yr + 1 for yr in years]].values).map("{:.1%}".format)
    out.columns = [label(yr) for yr in years]
    out["caught, all years"] = df.sum(axis=1).astype(int)
    if "Today's list" in df.index:
        out["years ahead of today"] = (df > df.loc["Today's list"]).sum(axis=1).astype(str) + f"/{len(years)}"
    return out

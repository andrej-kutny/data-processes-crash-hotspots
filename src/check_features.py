"""Feature check, run after features.py.

1. Volume features: rank zones by one feature, take the top 100 (the WP1 KPI) and report
   the share of all next-year KSI crashes inside them.
2. Mix features (shares): among zones with 10+ crashes in 3 years, compare next-year KSI
   per 100 past crashes in the top quarter of the share vs the rest (severity lift).
Uses train + validation rows only for the lift; the test year is reported but not used to choose.
"""
from pathlib import Path

import pandas as pd

TOP = 100
t = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "zone_year.csv")
TOTAL = {2023: 553, 2024: 470}  # feature year -> all KSI crashes in the next year (2024, 2025)


def capture(col, year):
    return t[t.year == year].nlargest(TOP, col).target_ksi_next.sum() / TOTAL[year]


volume = ["crashes_1y", "crashes_3y", "ksi_1y", "ksi_3y", "trend", "nbr_crashes_3y", "nbr_ksi_3y"]
print(pd.DataFrame({
    "validation (2024)": [capture(f, 2023) for f in volume],
    "test (2025)": [capture(f, 2024) for f in volume],
}, index=volume).map("{:.1%}".format).to_string(), "\n")

busy = t[(t.crashes_3y >= 10) & t.split.isin(["train", "validation"])]
rate = lambda d: 100 * d.target_ksi_next.sum() / d.crashes_3y.sum()
rows = {}
for s in [c for c in t.columns if c.endswith("_share")]:
    q = busy[s].quantile(0.75)
    high = busy[s] >= q if q > 0 else busy[s] > 0  # mostly-zero shares: "any" vs none
    rows[s] = {"KSI per 100 crashes, top quarter": rate(busy[high]),
               "rest": rate(busy[~high]), "lift": rate(busy[high]) / rate(busy[~high])}
print(pd.DataFrame(rows).T.sort_values("lift", ascending=False).round(2).to_string())
print(f"\n{len(busy):,} zone-years with 10+ crashes. Today's list = crashes_1y.")

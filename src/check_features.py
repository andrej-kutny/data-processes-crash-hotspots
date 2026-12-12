"""Feature check, run after features.py.

1. Volume features: rank zones by one feature, take the top 100 (the WP1 KPI) and report
   the share of all next-year KSI crashes inside them.
2. Mix features (shares): among zones with 10+ crashes in 3 years, compare next-year KSI
   per 100 past crashes in the top quarter of the share vs the rest (severity lift).
Uses train + validation rows only for the lift; the test year is reported but not used to choose.
3. Leakage check: rebuild the table from crashes up to 31 Dec of each feature year only and assert the features
   are identical. If any feature used a later crash, this fails.
"""
import pandas as pd

from features import DATA, build, load_crashes

TOP = 100
t = pd.read_csv(DATA / "processed" / "zone_year.csv")
c = load_crashes()
TOTAL = {yr: int((c.ksi & (c.year == yr + 1)).sum()) for yr in (2023, 2024)}  # feature year -> all KSI crashes next year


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

features = [k for k in t.columns if k not in ("split", "target_ksi_next")]
for yr in sorted(t.year.unique()):
    known = build(c[c.year <= yr], {yr: "check"})  # only what was known on 31 Dec yr
    full = t[t.year == yr]
    pd.testing.assert_frame_equal(known[features].reset_index(drop=True), full[features].reset_index(drop=True), check_dtype=False)
print(f"Leakage check passed: features of every year {sorted(map(int, t.year.unique()))} are identical when built from crashes up to 31 Dec only.")

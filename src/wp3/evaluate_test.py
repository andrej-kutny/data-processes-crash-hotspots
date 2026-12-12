"""WP3 evaluation: one honest test of the chosen model on data it has never seen.

Run after features.py (needs data/processed/zone_year.csv), from the same repo as compare_uncertainty.py.

Protocol, fixed before looking at the test:
  - Model: Poisson regression, same settings and feature transforms as compare_uncertainty.py.
  - Fit on every feature year whose target was already known on 31 Dec 2024: 2021, 2022, 2023
    (validation year included, no tuning).
  - Test: feature year 2024 -> crashes of 2025. Used once.
  - Measure (WP1 KPI): share of next year's KSI crashes that fall in the 100 top-ranked zones.
  - Baseline (WP1): today's list = the 100 zones with most crashes last year.
"""
import sys
from pathlib import Path
import json
import numpy as np, pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOP, TEST_YEAR, N = 100, 2024, 1000
WP1_BASELINE, WP1_CEILING = 0.187, 0.353      # numbers published in WP1 (2024 list vs 2025 crashes)
COUNTS = ["crashes_1y", "crashes_3y", "ksi_1y", "ksi_3y", "nbr_crashes_3y", "nbr_ksi_3y"]

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))  # shared feature code
t = pd.read_csv(root / "data" / "processed" / "zone_year.csv")
# all KSI crashes of the test target year, including the few outside the ranked zones (same denominator as WP1)
from features import load_crashes
_c = load_crashes(); TOTAL_ALL = int(_c[(_c.year == TEST_YEAR + 1) & _c.ksi].shape[0])
X = pd.get_dummies(t.drop(columns=["zx", "zy", "year", "split", "target_ksi_next"]), columns=["district"], dtype=float)
X[COUNTS] = np.log1p(X[COUNTS]); X["trend"] = np.sign(X.trend) * np.log1p(X.trend.abs())
y = t.target_ksi_next
train = (t.year < TEST_YEAR).values
test = (t.year == TEST_YEAR).values

model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=2000))
model.fit(X[train], y[train])
pred = model.predict(X[test])
today = t.crashes_1y.values[test]
yt = y.values[test]; n = len(yt); outside = TOTAL_ALL - int(yt.sum()); total = TOTAL_ALL

def top(s):                       # indices of the TOP highest scores (stable ties)
    return np.argsort(-s, kind="stable")[:TOP]
def caught(s, idx=None):
    s_, y_ = (s, yt) if idx is None else (s[idx], yt[idx])
    return y_[np.argsort(-s_, kind="stable")[:TOP]].sum() / (y_.sum() + outside)

m_top, b_top = top(pred), top(today)
res = {
    "test_zones": int(n), "ksi_crashes_2025": int(total),
    "model_caught_n": int(yt[m_top].sum()), "today_caught_n": int(yt[b_top].sum()),
    "model_share": yt[m_top].sum() / total, "today_share": yt[b_top].sum() / total,
    "ceiling_share": np.sort(yt)[::-1][:TOP].sum() / total, "outside_ranked_zones": outside,
    "zones_in_both_lists": int(len(set(m_top) & set(b_top))),
    "model_zones_with_ksi": int((yt[m_top] > 0).sum()), "today_zones_with_ksi": int((yt[b_top] > 0).sum()),
    "model_expected_ksi_top": float(pred[m_top].sum()), "model_actual_ksi_top": int(yt[m_top].sum()),
}
rng = np.random.default_rng(0)
bm, bb = [], []
for _ in range(N):
    idx = rng.integers(0, n, n); bm.append(caught(pred, idx)); bb.append(caught(today, idx))
bm, bb = np.array(bm), np.array(bb)
res.update({"model_90_lo": float(np.percentile(bm, 5)), "model_90_hi": float(np.percentile(bm, 95)),
            "today_90_lo": float(np.percentile(bb, 5)), "today_90_hi": float(np.percentile(bb, 95)),
            "gain_median_pts": float(np.median(bm - bb) * 100),
            "gain_90_lo_pts": float(np.percentile(bm - bb, 5) * 100), "gain_90_hi_pts": float(np.percentile(bm - bb, 95) * 100),
            "pct_resamples_model_beats_today": float(np.mean(bm > bb))})
res["one_crash_in_points"] = 100 / total

print(f"TEST: features {TEST_YEAR} -> crashes of {TEST_YEAR+1}; {n:,} zones, {total} KSI crashes; fitted on feature years < {TEST_YEAR}\n")
print(f"Today's list (top {TOP} by crashes last year): {res['today_share']:.1%}  = {res['today_caught_n']} of {total} KSI crashes"
      f"   [WP1 reported {WP1_BASELINE:.1%}{'  OK' if abs(res['today_share']-WP1_BASELINE) < 0.005 else '  <-- DIFFERS: check list definition'}]")
print(f"Poisson regression top {TOP}:                  {res['model_share']:.1%}  = {res['model_caught_n']} of {total} KSI crashes")
print(f"Hindsight ceiling (perfect top {TOP}):          {res['ceiling_share']:.1%}   [WP1 reported {WP1_CEILING:.1%}]")
print(f"\nGain over today's list: {res['model_caught_n']-res['today_caught_n']:+d} crashes = {res['gain_median_pts']:+.1f} pts (median of resamples)")
print(f"  90% range of the gain: {res['gain_90_lo_pts']:+.1f} to {res['gain_90_hi_pts']:+.1f} pts")
print(f"  Model 90% range: {res['model_90_lo']:.1%}-{res['model_90_hi']:.1%} | Today's list: {res['today_90_lo']:.1%}-{res['today_90_hi']:.1%}")
print(f"  Beats today's list in {res['pct_resamples_model_beats_today']:.0%} of {N} resamples of the zones")
print(f"  One KSI crash = {res['one_crash_in_points']:.2f} points")
print(f"\nBusiness view of the 100 flagged zones (false positive = flagged zone with no KSI crash next year):")
print(f"  Model: {res['model_zones_with_ksi']} hit, {TOP-res['model_zones_with_ksi']} false positives | Today: {res['today_zones_with_ksi']} hit, {TOP-res['today_zones_with_ksi']} false positives")
print(f"  KSI crashes missed (false negatives): model {total-res['model_caught_n']} of {total} | today {total-res['today_caught_n']} of {total}")
print(f"  Zones in both lists: {res['zones_in_both_lists']} of {TOP}")
print(f"  Calibration in the top {TOP}: model expected {res['model_expected_ksi_top']:.0f} KSI crashes, actual {res['model_actual_ksi_top']}")
(root / "data" / "processed" / "test_results.json").write_text(json.dumps(res, indent=1))

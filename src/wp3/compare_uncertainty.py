"""How sure are we that a model beats today's list? Run after features.py.

Resamples the validation zones (feature year 2023, crashes of 2024) 1,000 times and counts
how often each model's top 100 catches more KSI crashes than today's list (crashes last year).
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOP, YEAR, N = 100, 2023, 1000
COUNTS = ["crashes_1y", "crashes_3y", "ksi_1y", "ksi_3y", "nbr_crashes_3y", "nbr_ksi_3y"]
t = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "processed" / "zone_year.csv")
X = pd.get_dummies(t.drop(columns=["zx", "zy", "year", "split", "target_ksi_next"]), columns=["district"], dtype=float)
X[COUNTS] = np.log1p(X[COUNTS]); X["trend"] = np.sign(X.trend) * np.log1p(X.trend.abs())
y = t.target_ksi_next; train = t.year < YEAR; val = (t.year == YEAR).values
sc = lambda m: make_pipeline(StandardScaler(), m)
scores = {"Today's list": t.crashes_1y.values}
for name, m, binary in [("Poisson regression", sc(PoissonRegressor(alpha=1e-3, max_iter=2000)), False),
                        ("Linear regression", sc(LinearRegression()), False),
                        ("Logistic regression", sc(LogisticRegression(C=0.1, max_iter=2000)), True),
                        ("Random forest", RandomForestRegressor(300, criterion="poisson", min_samples_leaf=50, n_jobs=-1, random_state=0), False)]:
    m.fit(X[train], (y[train] > 0) if binary else y[train])
    scores[name] = m.predict_proba(X)[:, 1] if binary else m.predict(X)
yv = y.values[val]; n = val.sum(); rng = np.random.default_rng(0)
def caught(s, idx):
    s, yy = s[idx], yv[idx]
    return yy[np.argsort(-s, kind="stable")[:TOP]].sum() / yy.sum()
boot = {k: [] for k in scores}
for _ in range(N):
    idx = rng.integers(0, n, n)
    for k, s in scores.items(): boot[k].append(caught(s[val], idx))
base = np.array(boot["Today's list"])
print(f"Validation (2024), top {TOP} zones, {N} resamples of the zones:\n")
for k, v in boot.items():
    v = np.array(v); lo, hi = np.percentile(v, [5, 95])
    beat = "" if k == "Today's list" else f"   beats today's list in {np.mean(v > base):.0%} of resamples"
    print(f"{k:22s} {np.median(v):.1%}  (90% range {lo:.1%}–{hi:.1%}){beat}")

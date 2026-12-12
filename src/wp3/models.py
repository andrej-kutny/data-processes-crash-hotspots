"""Candidate models, simple first. Run after features.py.

Every model ranks the zones; we keep the top 100 (WP1 KPI) and count next year's KSI crashes
inside. Models are trained on the train years and compared on validation (feature year 2023,
crashes of 2024). The test year stays closed until one model is chosen: --test opens it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

TOP = 100
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # shared feature code in src/
from features import load_crashes  # noqa: E402
_c = load_crashes()
TOTAL = {t: int((_c.ksi & (_c.year == t + 1)).sum()) for t in (2023, 2024)}  # KSI crashes with coordinates in the next year: 553, 470
COUNTS = ["crashes_1y", "crashes_3y", "ksi_1y", "ksi_3y", "nbr_crashes_3y", "nbr_ksi_3y"]

t = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "processed" / "zone_year.csv")
X = pd.get_dummies(t.drop(columns=["zx", "zy", "year", "split", "target_ksi_next"]),
                   columns=["district"], dtype=float)
X[COUNTS] = np.log1p(X[COUNTS])  # counts are very skewed; logs help the linear models
X["trend"] = np.sign(X.trend) * np.log1p(X.trend.abs())
y = t.target_ksi_next
eval_year = 2024 if "--test" in sys.argv else 2023
train = t.year < eval_year  # final check on test retrains on train + validation
scaled = lambda m: make_pipeline(StandardScaler(), m)

# name -> (model, fits a yes/no target?)
MODELS = {
    "Linear regression": (scaled(LinearRegression()), False),
    "Polynomial regression (degree 2, ridge)": (make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=100)), False),
    "Poisson regression": (scaled(PoissonRegressor(alpha=1e-3, max_iter=2000)), False),
    "Logistic regression (any KSI)": (scaled(LogisticRegression(C=0.1, max_iter=2000)), True),
    "Naive Bayes (any KSI)": (GaussianNB(), True),
    "Decision tree (depth 4, Poisson)": (DecisionTreeRegressor(criterion="poisson", max_depth=4, min_samples_leaf=100, random_state=0), False),
    "Random forest (Poisson)": (RandomForestRegressor(300, criterion="poisson", min_samples_leaf=50, n_jobs=-1, random_state=0), False),
    "Gradient boosting (Poisson)": (HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=200,
                                                                  max_leaf_nodes=15, min_samples_leaf=50, random_state=0), False),
}


def caught(score):
    rows = t.year == eval_year
    return int(t[rows].assign(s=np.asarray(score)[rows]).nlargest(TOP, "s").target_ksi_next.sum())


results = {"Today's list (crashes last year)": caught(t.crashes_1y),
           "Crashes last 3 years": caught(t.crashes_3y)}
for name, (model, binary) in MODELS.items():
    model.fit(X[train], (y[train] > 0) if binary else y[train])
    results[name] = caught(model.predict_proba(X)[:, 1] if binary else model.predict(X))

res = pd.Series(results).to_frame("KSI crashes caught")
res["share"] = (res["KSI crashes caught"] / TOTAL[eval_year]).map("{:.1%}".format)
print(f"Top {TOP} zones, {'TEST (2025)' if eval_year == 2024 else 'validation (2024)'}, "
      f"{TOTAL[eval_year]} KSI crashes in the year:\n")
print(res.to_string())
print("\nOne crash = 0.2 points. Differences of a few crashes are noise.")

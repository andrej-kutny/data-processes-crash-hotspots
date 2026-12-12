"""Candidate models over four years, against today's list. Run after tune.py.

Every model ranks the zones; the top 100 are scored on next year's KSI crashes (WP1 KPI).
Tree models use the settings tune.py found for them on the tuning years (data/processed/model.json).
Then the chosen model vs today's list at other list sizes, to see whether the top-100 result is typical.

    python src/models.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import GROUPS, TOTAL, TUNE, WP3, YEARS, caught, chosen, fit_predict, label, poisson, shares_table, t

ALL = sum(GROUPS.values(), [])
scaled = lambda m: make_pipeline(StandardScaler(), m)


class Binary:
    """Fits a yes/no target (any KSI crash next year) and ranks by its probability."""
    def __init__(self, m): self.m = m
    def fit(self, X_, y_): self.m.fit(X_, y_ > 0); return self
    def predict(self, X_): return self.m.predict_proba(X_)[:, 1]


if __name__ == "__main__":
    model, cols, spec = chosen()
    rf, rf_cols, rf_spec = chosen("random_forest")
    hgb, hgb_cols, hgb_spec = chosen("gradient_boosting")
    alpha = spec["params"]["alpha"]
    print(f"Tuned settings (tune.py): random forest {rf_spec['params']}; gradient boosting {hgb_spec['params']}\n")
    MODELS = {  # name -> (model, columns)
        "Linear regression": (scaled(LinearRegression()), WP3),
        "Logistic regression (any KSI)": (Binary(scaled(LogisticRegression(C=0.1, max_iter=2000))), WP3),
        "Naive Bayes (any KSI)": (Binary(GaussianNB()), WP3),
        "Decision tree (depth 4, Poisson)": (DecisionTreeRegressor(criterion="poisson", max_depth=4, min_samples_leaf=100, random_state=0), ALL),
        "Random forest (Poisson, tuned)": (rf, rf_cols),
        "Gradient boosting (Poisson, tuned)": (hgb, hgb_cols),
        "Poisson, WP3 (36 crash columns, alpha 0.001)": (poisson(1e-3), WP3),
        f"Poisson, chosen ({len(cols)} columns, alpha {alpha:g})": (model, cols),
    }
    results = {"Today's list": {yr: caught(t.crashes_1y, yr) for yr in YEARS},
               "Crashes last 3 years": {yr: caught(t.crashes_3y, yr) for yr in YEARS},
               "KSI last 3 years": {yr: caught(t.ksi_3y, yr) for yr in YEARS}}
    preds = {}
    for name, (m, c) in MODELS.items():
        preds[name] = fit_predict(m, c)
        results[name] = {yr: caught(preds[name][yr], yr) for yr in YEARS}
    print(f"\nTop {100} zones, share of next year's KSI crashes. Choices made on {', '.join(label(yr) for yr in TUNE)} only.")
    print(shares_table(results).to_string())
    print(f"KSI crashes per year: {dict(zip(map(label, YEARS), TOTAL[[yr + 1 for yr in YEARS]].tolist()))}; one crash = ~0.2 pts")

    p = preds[list(MODELS)[-1]]
    print("\nChosen model minus today's list, KSI crashes caught, by list size (top-100 is the WP1 KPI, the others a robustness check):")
    curve = pd.DataFrame({label(yr): {k: caught(p[yr], yr, k) - caught(t.crashes_1y, yr, k) for k in (25, 50, 100, 200, 500, 1000)}
                          for yr in YEARS})
    curve["all years"] = curve.sum(axis=1)
    curve["years ahead"] = (curve[[label(yr) for yr in YEARS]] > 0).sum(axis=1).astype(str) + f"/{len(YEARS)}"
    print(curve.rename_axis("top k zones").to_string())

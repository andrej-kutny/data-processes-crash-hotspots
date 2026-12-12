"""Hyperparameter tuning and feature selection, on the tuning years only (crashes of 2023 and 2024).
Run after features.py and sources.py.

  1. Poisson regression: L2 penalty (alpha), all feature groups.
  2. Feature selection: backward by group. Each round drops the group whose removal helps most; stops when
     every removal makes the model worse. Volume always stays (it is today's list).
  3. Poisson alpha tuned again on the kept groups.
  4. Random forest and gradient boosting (Poisson loss): grid search, all columns (trees pick their own).
  5. Decision rule, fixed before looking: keep the Poisson regression (one rate ratio per feature, explainable)
     unless a tree model lowers deviance by more than 1%.
Every choice uses Poisson deviance over all ~3,900 zones: far less noisy than the top-100 count (one crash = 0.2 pts).
Writes data/processed/model.json, read by models.py, evaluate.py, explain.py and score.py.

    python src/tune.py
"""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_poisson_deviance

from common import GROUPS, MODEL_FILE, TOTAL, TUNE, caught, fit_predict, label, poisson, rows, t, y

ALPHAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1]
ALL = sum(GROUPS.values(), [])
RF_GRID = {"min_samples_leaf": [10, 20, 50, 100], "max_features": [0.3, 0.5, 1.0]}
HGB_GRID = {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [3, 7, 15], "min_samples_leaf": [50, 100, 200],
            "max_iter": [100, 300]}
TREE_MARGIN = 0.01


def evaluate(model, cols):
    p = fit_predict(model, cols, TUNE)
    dev = np.mean([mean_poisson_deviance(y[rows(yr)], np.clip(p[yr][rows(yr)], 1e-6, None)) for yr in TUNE])
    return {**{label(yr): f"{caught(p[yr], yr) / TOTAL[yr + 1]:.1%}" for yr in TUNE},
            "caught": sum(caught(p[yr], yr) for yr in TUNE), "deviance": round(float(dev), 5)}


def columns(groups):
    return sum((GROUPS[g] for g in groups), [])


def tune_alpha(groups):
    res = {a: evaluate(poisson(a), columns(groups)) for a in ALPHAS}
    print(pd.DataFrame(res).T.rename_axis("alpha").to_string(), "\n")
    return min(res, key=lambda a: res[a]["deviance"]), res


def grid(make, space):
    res = {}
    for values in itertools.product(*space.values()):
        params = dict(zip(space, values))
        res[json.dumps(params)] = evaluate(make(**params), ALL)
    df = pd.DataFrame(res).T.sort_values("deviance")
    print(df.head(5).to_string(), f"\n   ({len(df)} settings tried, best 5 shown)\n")
    return json.loads(df.index[0]), df.iloc[0].to_dict()


def rf(**p):
    return RandomForestRegressor(300, criterion="poisson", n_jobs=-1, random_state=0, **p)


def hgb(**p):
    return HistGradientBoostingRegressor(loss="poisson", l2_regularization=1.0, random_state=0, **p)


if __name__ == "__main__":
    print(f"Today's list on the tuning years: " + ", ".join(f"{label(yr)} {caught(t.crashes_1y, yr) / TOTAL[yr + 1]:.1%}" for yr in TUNE)
          + f", caught {sum(caught(t.crashes_1y, yr) for yr in TUNE)}\n")

    print("1) POISSON REGULARISATION, all groups")
    alpha, _ = tune_alpha(list(GROUPS))
    print(f"   -> alpha {alpha:g}\n")

    print("2) FEATURE SELECTION, backward by group")
    kept, best = list(GROUPS), evaluate(poisson(alpha), columns(GROUPS))
    print(f"   all groups: {best}")
    while True:
        trials = {g: evaluate(poisson(alpha), columns([k for k in kept if k != g])) for g in kept if g != "volume"}
        for g, r in trials.items():
            print(f"   without {g:20s} {r}")
        g = min(trials, key=lambda g: trials[g]["deviance"]) if trials else None
        if g is None or trials[g]["deviance"] > best["deviance"]:
            break
        kept, best = [k for k in kept if k != g], trials[g]
        print(f"   -> drop {g}\n")
    print(f"   -> keep {kept}\n")

    print("3) POISSON REGULARISATION again, kept groups")
    alpha, res = tune_alpha(kept)
    pois = {"family": "poisson", "params": {"alpha": alpha}, "groups": kept, "columns": columns(kept), "tuning": res[alpha]}

    print("4a) RANDOM FOREST (Poisson criterion, 300 trees), all columns")
    p, r = grid(rf, RF_GRID)
    forest = {"family": "random_forest", "params": p, "groups": list(GROUPS), "columns": ALL, "tuning": r}
    print("4b) GRADIENT BOOSTING (Poisson loss), all columns")
    p, r = grid(hgb, HGB_GRID)
    boost = {"family": "gradient_boosting", "params": p, "groups": list(GROUPS), "columns": ALL, "tuning": r}

    best_tree = min([forest, boost], key=lambda m: m["tuning"]["deviance"])
    gain = 1 - best_tree["tuning"]["deviance"] / pois["tuning"]["deviance"]
    pick = best_tree if gain > TREE_MARGIN else pois
    print(f"5) DECISION: best tree model ({best_tree['family']}) lowers deviance by {gain:+.2%} vs Poisson "
          f"(needs > {TREE_MARGIN:.0%}) -> {pick['family']}")
    MODEL_FILE.write_text(json.dumps({"chosen": pick, "poisson": pois, "random_forest": forest, "gradient_boosting": boost},
                                     indent=1, default=str))
    print(f"   {pick['family']} {pick['params']}, {len(pick['columns'])} columns -> {MODEL_FILE.name}")

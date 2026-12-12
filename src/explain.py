"""What drives the chosen model, in the logic of the use case. Run after tune.py.

  1. Effect of each feature GROUP: zone at the 90th percentile of the group's contribution vs the median zone.
     Groups, not single columns: crashes last year and last 3 years move together (r = 0.92), so their single
     coefficients trade off and can even flip sign; the group effect is stable.
  2. Stability: the same effects fitted on 2021-22, 2021-23 and 2021-24, as the model would be refitted each year.
  3. Hypothesis 3 (WP1, "busy is not dangerous"): with crash history held fixed, does traffic raise or lower the risk?
  4. Zones the model moves into and out of today's top 100 for 2025, with street, reasons and what happened.

    python src/explain.py
"""
import numpy as np
import pandas as pd

from common import GROUPS, TOP, X, chosen, crashes, rows, t, y

model, cols, spec = chosen()
assert spec["family"] == "poisson", "explain.py reads Poisson coefficients; for a tree model use permutation importance"
groups = {g: [c for c in GROUPS[g] if c in cols] for g in spec["groups"]}


def fit(last_year):
    tr = (t.year <= last_year).values
    model.fit(X.loc[tr, cols], y[tr])
    sc, pr = model[0], model[-1]
    contrib = pd.DataFrame((X[cols].values - sc.mean_) / sc.scale_ * pr.coef_, columns=cols, index=t.index)  # log-rate terms
    return pd.DataFrame({g: contrib[c].sum(axis=1) for g, c in groups.items()}), pd.Series(pr.coef_ / sc.scale_, cols)


if __name__ == "__main__":
    print(f"Chosen model: Poisson regression, alpha {spec['params']['alpha']}, groups {spec['groups']}\n")
    print("1-2) GROUP EFFECT: expected KSI crashes, zone at the 90th percentile of the group vs the median zone (rate ratio)")
    effects = {}
    for last in (2022, 2023, 2024):  # refitted as each new year of targets arrives
        g, _ = fit(last - 1)
        r = rows(2024)
        effects[f"fitted to {last}"] = np.exp(g[r].quantile(0.9) - g[r].median())
    print(pd.DataFrame(effects).round(2).to_string(), "\n")

    g, coef = fit(2023)  # the model that ranked 2025 (trained on feature years 2021-2023)
    print("Single columns (per +1 log unit for counts, per +1 share for mixes); read with care, columns in a group overlap:")
    print(coef.round(3).to_string(), "\n")

    print("3) HYPOTHESIS 3, busy is not dangerous: traffic coefficients with crash history held fixed")
    for c in [c for g_ in ("traffic + junctions", "sensor traffic") for c in groups.get(g_, [])]:
        print(f"   {c:16s} {coef[c]:+.3f}  -> {'lower' if coef[c] < 0 else 'higher'} risk per crash history at more {c}")

    print("\n4) ZONES THE MODEL MOVES, test year 2025 (ranked on 31 Dec 2024)")
    r = rows(2024)
    z = t[r].assign(model=model.predict(X.loc[r, cols]), ksi_2025=y[r]).reset_index(drop=True)
    gz = g[r].reset_index(drop=True)
    z["rank_model"] = z.model.rank(ascending=False, method="first").astype(int)
    z["rank_today"] = z.crashes_1y.rank(ascending=False, method="first").astype(int)
    names = crashes[crashes.year.between(2022, 2024)].groupby(["zx", "zy"]).place.agg(lambda s: s.mode().iat[0])
    z["street"] = [names.get((a, b), "?") for a, b in zip(z.zx, z.zy)]
    lift = (gz - gz.median()).drop(columns="volume")  # beyond crash volume, which every list already uses
    z["beyond volume"] = [f"{g_} x{np.exp(v):.2f}" for g_, v in zip(lift.idxmax(axis=1), lift.max(axis=1))]
    z["lowest"] = [f"{g_} x{np.exp(v):.2f}" for g_, v in zip(lift.idxmin(axis=1), lift.min(axis=1))]
    show = ["rank_today", "rank_model", "street", "district", "crashes_3y", "ksi_3y", "motorbike_share", "beyond volume", "lowest", "ksi_2025"]
    added = z[(z.rank_model <= TOP) & (z.rank_today > TOP)].sort_values("rank_model")
    dropped = z[(z.rank_today <= TOP) & (z.rank_model > TOP)].sort_values("rank_today")
    for name, d in [("ADDED by the model", added), ("DROPPED by the model", dropped)]:
        print(f"\n{name}: {len(d)} zones, {d.ksi_2025.sum()} KSI crashes in 2025, {int((d.ksi_2025 > 0).sum())} zones with one or more")
        print(d[show].round(2).to_string(index=False))

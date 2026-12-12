"""A WEEKLY zone model (a teammate's answer to the WP3 feedback on weekly vs yearly). Reads data/raw/crashes/.

    python src/weekly_model.py      # data up to last Sunday (LAG 0)
    python src/weekly_model.py 6    # data 6 weeks late, as crash files arrive in practice

Question: each Monday, which zones should patrols go to this week?
Row = one 250 m zone at the start of week w. Features use only crashes up to week w-1-LAG.
Target = KSI crashes (someone killed or seriously injured) in the zone during week w.
Evaluation years 2023, 2024, 2025: train on earlier weeks only, rank zones every Monday, flag the top K,
and count the share of that year's KSI crashes that fall in a flagged zone-week.
Baselines: (a) today's list = top K zones by crashes last calendar year, the same every week;
           (b) a naive weekly list = top K zones by crashes in the last 52 weeks, refreshed every Monday.
"""
import sys, warnings
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
from features import load_crashes

LAG = int(sys.argv[1]) if len(sys.argv) > 1 else 0          # weeks between the last crash we know and the Monday list
KS = (20, 100); YEARS = (2023, 2024, 2025); N_BOOT = 2000

c = load_crashes()
date = pd.to_datetime(c.fecha, format="%d/%m/%Y")
monday0 = pd.Timestamp("2018-12-31")
c = c.assign(week=((date - monday0).dt.days // 7).astype(int))
zones = c[["zx", "zy"]].drop_duplicates().reset_index(drop=True)
zid = {(a, b): i for i, (a, b) in enumerate(zip(zones.zx, zones.zy))}
Z, W = len(zones), int(c.week.max()) + 1
zi = np.array([zid[(a, b)] for a, b in zip(c.zx, c.zy)])
C = np.zeros((Z, W)); K = np.zeros((Z, W))
np.add.at(C, (zi, c.week.values), 1); np.add.at(K, (zi, c.week.values), c.ksi.values.astype(float))
cs = lambda M: np.concatenate([np.zeros((Z, 1)), np.cumsum(M, axis=1)], axis=1)
CC, KK = cs(C), cs(K)
rows_, cols_ = [], []
for (a, b), i in zid.items():
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            j = zid.get((a + dx, b + dy))
            if j is not None and (dx or dy): rows_.append(i); cols_.append(j)
NB = sparse.csr_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(Z, Z))
week_year = (monday0 + pd.to_timedelta(np.arange(W) * 7, unit="D")).year.values

def win(M, k, n): return M[:, k + 1] - M[:, max(k + 1 - n, 0)]
def feats(w):
    k = w - 1 - LAG
    f = {"c4": win(CC, k, 4), "c13": win(CC, k, 13), "c52": win(CC, k, 52), "c104": win(CC, k, 104),
         "k13": win(KK, k, 13), "k52": win(KK, k, 52), "k104": win(KK, k, 104),
         "season_c": CC[:, w - 50 - LAG] - CC[:, w - 55 - LAG], "season_k": KK[:, w - 50 - LAG] - KK[:, w - 55 - LAG]}
    f["nbr_c52"] = NB @ f["c52"]; f["nbr_k104"] = NB @ f["k104"]
    X = np.log1p(np.column_stack(list(f.values())))
    return X, f["c104"] > 0
NAMES = ["c4", "c13", "c52", "c104", "k13", "k52", "k104", "season_c", "season_k", "nbr_c52", "nbr_k104"]
first = 105 + LAG
data = {w: feats(w) for w in range(first, W)}

def stack(weeks):
    Xs, ys, ws = [], [], []
    for w in weeks:
        X, act = data[w]; Xs.append(X[act]); ys.append(K[act, w]); ws.append(np.full(act.sum(), w))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)

def top_idx(score, k): return np.argsort(-score, kind="stable")[:k]
def evaluate(year, make):
    train_w = [w for w in range(first, W) if week_year[w] < year and w + 0 <= W - 1]
    Xtr, ytr, _ = stack(train_w)
    mdl = make().fit(Xtr, ytr)
    weeks = [w for w in range(first, W) if week_year[w] == year]
    prev = {kk: set() for kk in KS}
    prev_year = np.where(week_year == year - 1)[0]
    ann = (C[:, prev_year[0]:prev_year[-1] + 1].sum(axis=1))
    hit = {m: {kk: [] for kk in KS} for m in ("model", "today", "naive")}; tot = []; dev = []
    for w in weeks:
        X, act = data[w]; ids = np.where(act)[0]
        s = mdl.predict(X[act]); y = K[:, w]; tot.append(y.sum())
        dev.append(mean_poisson_deviance(y[ids], np.clip(s, 1e-6, None)) * len(ids))
        for kk in KS:
            hit["model"][kk].append(y[ids[top_idx(s, kk)]].sum())
            hit["naive"][kk].append(y[ids[top_idx(X[act][:, 2], kk)]].sum())
            hit["today"][kk].append(y[top_idx(ann, kk)].sum())
    return {m: {kk: np.array(v) for kk, v in d.items()} for m, d in hit.items()}, np.array(tot), sum(dev) / sum(len(np.where(data[w][1])[0]) for w in weeks)

PO = lambda a: (lambda: make_pipeline(StandardScaler(), PoissonRegressor(alpha=a, max_iter=3000)))
print(f"Weekly model, LAG = {LAG} weeks (last crash known = {LAG} full weeks before the Monday list)\n")
# 1) tune the regularisation on 2023 only
print("Tuning on 2023 (train: 2021-22), Poisson deviance per zone-week:")
best, bd = None, 9
for a in (0.01, 0.1, 1, 10, 100):
    _, _, d = evaluate(2023, PO(a)); print(f"  alpha={a:<6g} deviance={d:.5f}")
    if d < bd: bd, best = d, a
print(f"  -> alpha = {best}\n")
res = {}
for yr in YEARS:
    hits, tot, d = evaluate(yr, PO(best)); res[yr] = (hits, tot)
    hb, _, _ = evaluate(yr, lambda: HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=100, max_leaf_nodes=8, min_samples_leaf=200, random_state=0))
    res[yr] = (hits, tot, hb)
print("Share of the year's KSI crashes inside the flagged zone-weeks (K zones flagged each Monday):\n")
for kk in KS:
    print(f"K = {kk} zones a week ({kk*52} zone-weeks a year)")
    print(f"  {'year':6s}{'KSI':>5s}  {'today (static)':>15s}{'naive 52w':>12s}{'Poisson':>10s}{'boosting':>10s}")
    for yr in YEARS:
        h, tot, hb = res[yr]; T = tot.sum()
        print(f"  {yr:<6d}{int(T):>5d}  {h['today'][kk].sum()/T:>14.1%} {h['naive'][kk].sum()/T:>11.1%} {h['model'][kk].sum()/T:>9.1%} {hb['model'][kk].sum()/T:>9.1%}")
    T3 = sum(res[y][1].sum() for y in YEARS)
    m = {k: sum(res[y][0][k][kk].sum() for y in YEARS) / T3 for k in ("today", "naive", "model")}
    print(f"  {'pooled':6s}{int(T3):>5d}  {m['today']:>14.1%} {m['naive']:>11.1%} {m['model']:>9.1%}\n")
# paired bootstrap over weeks for the pooled gap
rng = np.random.default_rng(0)
print("Pooled 2023-2025: gap of the Poisson model in percentage points, resampling the weeks (lists fixed), 90% range")
for kk in KS:
    mod = np.concatenate([res[y][0]["model"][kk] for y in YEARS]); tod = np.concatenate([res[y][0]["today"][kk] for y in YEARS])
    nai = np.concatenate([res[y][0]["naive"][kk] for y in YEARS]); tt = np.concatenate([res[y][1] for y in YEARS]); n = len(tt)
    for nm, base in (("today's static list", tod), ("naive 52-week list", nai)):
        g = []
        for _ in range(N_BOOT):
            i = rng.integers(0, n, n); g.append((mod[i].sum() - base[i].sum()) / tt[i].sum() * 100)
        g = np.array(g); print(f"  K={kk:<3d} vs {nm:20s} {((mod.sum()-base.sum())/tt.sum())*100:+.1f} pts  ({np.percentile(g,5):+.1f} to {np.percentile(g,95):+.1f})  ahead in {np.mean(g>0):.0%}")

# the regularisation was tuned on 2023, so 2024-2025 are the years that did not pick anything
print("\nOnly 2024-2025 (years not used for tuning), pooled:")
for kk in KS:
    ys = (2024, 2025)
    mod = np.concatenate([res[y][0]["model"][kk] for y in ys]); tod = np.concatenate([res[y][0]["today"][kk] for y in ys])
    tt = np.concatenate([res[y][1] for y in ys]); n = len(tt); g = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n); g.append((mod[i].sum() - tod[i].sum()) / tt[i].sum() * 100)
    g = np.array(g)
    print(f"  K={kk:<3d} model {mod.sum()/tt.sum():.1%} vs today's static list {tod.sum()/tt.sum():.1%} of {int(tt.sum())} KSI: "
          f"{((mod.sum()-tod.sum())/tt.sum())*100:+.1f} pts ({np.percentile(g,5):+.1f} to {np.percentile(g,95):+.1f}), ahead in {np.mean(g>0):.0%}")

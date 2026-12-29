"""Claims the team made while writing the final deliverable, each checked on the data. Run after tune.py (uses the chosen model).

  1. "There are ~9 KSI crashes a week, usually in different zones": too few to rank zones week by week.
  2. "Most KSI crashes happen at night."
  3. "The zones with KSI crashes change from year to year."
  4. "Weather changes the number of crashes, not the number of KSI crashes."
  5. "Weather is the same across Madrid: one station is enough, more stations would not help."
  6. "A CHANGE in the weather (temperature jump, first rain after dry days, snow, fog) brings more crashes, maybe KSI too."
  7. "So we could live-predict which zones are dangerous under the current weather": on days with a given weather,
     do the (serious) crashes fall in other zones than usual? Also Alexander's per-zone rain share in the yearly model.

    python src/claims.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fetch
from features import load_crashes
from when import CAL, WEATHER_NOW, daily_weather, table

c = load_crashes()
c["date"] = pd.to_datetime(c.fecha, format="%d/%m/%Y")
c["hour"] = c.hora.str.split(":").str[0].astype(int)
c["zone"] = list(zip(c.zx, c.zy))
k = c[c.ksi].sort_values("date")
rng = np.random.default_rng(0)

print("1) WEEKLY: how many KSI crashes, and do they repeat in the same zone?")
full = k[(k.date >= "2019-01-07") & (k.date < k.date.max() - pd.Timedelta(days=7)) & (k.year != 2020)]
wk = full.groupby(full.date.dt.to_period("W")).agg(ksi=("ksi", "size"), zones=("zone", "nunique"))
print(f"   KSI crashes per week: mean {wk.ksi.mean():.1f} (10-90%: {wk.ksi.quantile(.1):.0f}-{wk.ksi.quantile(.9):.0f}), "
      f"in {wk.zones.sum() / wk.ksi.sum():.0%} distinct zones; ~3,900 zones are ranked")
gap = k.groupby("zone").date.diff().dt.days[k.date >= "2020-01-01"]
print(f"   a KSI crash's zone had another KSI crash in the 4 weeks before: {(gap <= 28).mean():.1%}; "
      f"in the year before: {(gap <= 365).mean():.1%}")

print("\n2) NIGHT")
night = (c.hour >= 21) | (c.hour < 7)
print(f"   21-07h (42% of the hours): {night[c.ksi].mean():.0%} of KSI crashes, {night.mean():.0%} of all crashes; "
      f"KSI per 100 crashes: night {100 * c.ksi[night].mean():.1f}, day {100 * c.ksi[~night].mean():.1f}")
by3 = k.groupby(k.hour // 3).size() / len(k)
print("   KSI crashes by hour: " + ", ".join(f"{3 * h:02d}-{3 * h + 3:02d}h {v:.0%}" for h, v in by3.items()))

print("\n3) DO THE ZONES CHANGE? zones with a KSI crash in one year, and the next")
for t in range(2021, 2026):
    a, b = set(k.zone[k.year == t]), k[k.year == t + 1]
    print(f"   {t}->{t + 1}: {len(a & set(b.zone)) / len(a):.0%} of {len(a)} zones with KSI in {t} have one again; "
          f"{b.zone.isin(a).mean():.0%} of {t + 1}'s KSI crashes are in those zones")

print("\n4) WEATHER: CRASHES OR SEVERITY? police-reported weather of each crash (unknown/blank left out)")
known = c[c.weather.isin(["Despejado", "Nublado", "Lluvia débil", "LLuvia intensa"])]
wet = known.weather.str.contains("luvia", case=False)
for name, m in [("all hours", slice(None)), ("day 07-21h", ~night), ("night 21-07h", night)]:
    s = known.ksi[m]
    r = s[wet[m]].mean() / s[~wet[m]].mean()
    se = np.sqrt(1 / s[wet[m]].sum() + 1 / s[~wet[m]].sum())  # log risk ratio, Poisson approximation
    print(f"   {name:13s} KSI per 100 crashes: rain {100 * s[wet[m]].mean():.2f} vs dry {100 * s[~wet[m]].mean():.2f} "
          f"-> ratio {r:.2f} (90% range {r * np.exp(-1.645 * se):.2f}-{r * np.exp(1.645 * se):.2f}); rain crashes {wet[m].sum():,}")
print("   (crash counts: when.py finds rainy hours have 1.19x the crashes and 0.93x the KSI crashes of comparable dry hours)")

print("\n5) IS THE WEATHER THE SAME ACROSS MADRID? rain reported in the same hour by crashes in different districts")
dh = known.assign(wet=wet, hr=known.date + pd.to_timedelta(known.hour, unit="h")).groupby(["hr", "district"]).wet.mean().round()
per = dh.groupby(level="hr").agg(["sum", "size"])
per = per[per["size"] >= 2]
pairs = lambda n: n * (n - 1) / 2
agree = (pairs(per["sum"]) + pairs(per["size"] - per["sum"])).sum() / pairs(per["size"]).sum()
p = dh.mean()
kappa = lambda po, pe: (po - pe) / (1 - pe)
print(f"   {pairs(per['size']).sum():,.0f} pairs of districts in {len(per):,} hours: same answer (rain / no rain) {agree:.1%}, "
      f"Cohen's kappa {kappa(agree, p ** 2 + (1 - p) ** 2):.2f}")
w = pd.read_csv(fetch.weather(), parse_dates=["time"]).set_index("time")
grid = (w.precipitation >= 0.1).reindex(known.date + pd.to_timedelta(known.hour, unit="h")).values
ok = ~pd.isna(grid)
g, r_ = grid[ok].astype(bool), wet.values[ok]
po, pg = (g == r_).mean(), g.mean()
print(f"   one grid point (Open-Meteo) vs each crash report: same answer {po:.1%}, kappa {kappa(po, pg * r_.mean() + (1 - pg) * (1 - r_.mean())):.2f}; "
      f"{g[r_].mean():.0%} of crashes reported in rain fall in a grid-rain hour")

print("\n6) WEATHER CHANGE vs the previous 7 days, day by day (Madrid total; 2020 left out)")
d = table()
dt = d.tmax - d.tmax_7d
bins = pd.cut(dt, [-np.inf, -5, -2, 2, 5, np.inf], labels=["drop>5C", "drop2-5C", "same", "rise2-5C", "rise>5C"])
d = d.join(pd.get_dummies(bins, prefix="t", dtype=float).drop(columns="t_same"))
hum = d.humidity - d.humidity.rolling(7).mean().shift(1)
d["humid_jump"] = (hum >= 20).astype(float)
d = d.dropna()
NEW = ["t_drop>5C", "t_drop2-5C", "t_rise2-5C", "t_rise>5C", "humid_jump"]
CHANGE = NEW + ["first_rain", "snow"]  # first_rain (rain after 7+ dry days) and snow are already in "weather today"
print("   days with each: " + ", ".join(f"{x} {int(d[x].sum())}" for x in CHANGE + ["fog"]))
print("   (fog, weather code 45/48, never occurs in this archive; visibility is tested with METAR airport reports in plots.py)")
sets = {"calendar + weather today": CAL(d) + WEATHER_NOW, "+ change vs last 7 days": CAL(d) + WEATHER_NOW + NEW}
for target in ["crashes", "ksi"]:
    rows = {}
    for year in range(2022, 2027):
        tr, te = d.year < year, d.year == year
        dev0 = mean_poisson_deviance(d.loc[te, target], np.full(te.sum(), d.loc[tr, target].mean()))
        for name, cols in sets.items():
            m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-2, max_iter=1000)).fit(d.loc[tr, cols], d.loc[tr, target])
            rows.setdefault(name, {})[year] = 1 - mean_poisson_deviance(d.loc[te, target], m.predict(d.loc[te, cols])) / dev0
    print(f"\n   {target.upper()} per day: deviance explained in the next (unseen) year")
    print("   " + pd.DataFrame(rows).T.map("{:+.1%}".format).to_string().replace("\n", "\n   "))
    cols = sets["+ change vs last 7 days"]
    fit = lambda dd: pd.Series(PoissonRegressor(alpha=1e-4, max_iter=3000).fit(dd[cols], dd[target]).coef_, cols)[CHANGE]
    est = np.exp(fit(d))
    boot = np.exp(pd.DataFrame([fit(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(200)]))
    print("   rate ratio (90% range, resampling days): " + ", ".join(
        f"{x} {est[x]:.2f} ({boot[x].quantile(.05):.2f}-{boot[x].quantile(.95):.2f})" for x in CHANGE))

print("\n7) LIVE LIST BY WEATHER: on days with this weather (grid point), top 100 zones by past crashes on such days vs today's list."
      "\n   Each year 2023-2026 ranked from the 3 years before; counts pooled over the 4 years")
dw = daily_weather()
day = c.date.dt.normalize()
cond = {"rainy day (>= 1 mm)": dw.rainy == 1, "first rain after 7+ dry days": dw.first_rain == 1,
        "temperature +-5C vs last 7 days": (dw.tmax - dw.tmax_7d).abs() >= 5, "all days (check)": dw.rainy >= 0}
for name, flag in cond.items():
    on = day.map(flag).fillna(False).astype(bool)
    n = {"KSI": [0, 0, 0], "crashes": [0, 0, 0]}  # total, today's list, weather list
    for yr in range(2023, 2027):
        past = c[c.year.between(yr - 3, yr - 1)]
        today = c.zone[c.year == yr - 1].value_counts().index[:100]
        wlist = past.zone[on].value_counts().add(0.01 * past.zone.value_counts(), fill_value=0).nlargest(100).index
        for what, m in [("KSI", c.ksi), ("crashes", c.ksi | True)]:
            z = c.zone[(c.year == yr) & on & m]
            n[what] = [n[what][0] + len(z), n[what][1] + z.isin(today).sum(), n[what][2] + z.isin(wlist).sum()]
    print(f"   {name:32s} {flag.mean():4.0%} of days | " + " | ".join(
        f"{w}: today's list {a / tot:.1%}, weather list {b / tot:.1%} (of {tot:,})" for w, (tot, a, b) in n.items()))

from common import YEARS, X, caught, chosen, rows, t, y  # noqa: E402  (loads the zone-year table only for this part)

known_ = c.weather.isin(["Despejado", "Nublado", "Lluvia débil", "LLuvia intensa"])
g = c.assign(r=known_ & c.weather.str.contains("luvia", case=False), n=known_).groupby(["zx", "zy", "year"])[["r", "n"]].sum()
g3 = pd.concat([g.reset_index().assign(year=lambda d_, k_=k_: d_.year + k_) for k_ in range(3)]).groupby(["zx", "zy", "year"]).sum()
m3 = t[["zx", "zy", "year"]].merge(g3.reset_index(), how="left").fillna(0)
Xr = X.assign(rain_share=((m3.r + 0.08 * 5) / (m3.n + 5)).values)  # smoothed towards the city share (~8%), as Alexander did
model, cols, _ = chosen()
print("\n   Per-zone rain share (police reports, 3 years) added to the chosen yearly model:")
for name, cs in [("chosen", cols), ("+ rain share", cols + ["rain_share"])]:
    dev, hits = [], []
    for yr in YEARS:
        s_ = model.fit(Xr.loc[(t.year < yr).values, cs], y[(t.year < yr).values]).predict(Xr[cs])
        dev.append(mean_poisson_deviance(y[rows(yr)], s_[rows(yr)]))
        hits.append(caught(s_, yr))
    print(f"   {name:14s} deviance: tuning {np.mean(dev[:2]):.4f}, held out {np.mean(dev[2:]):.4f} | KSI caught in top 100 {hits} = {sum(hits)}")

print("\n8) ONE MONTH OF TRAFFIC IS ENOUGH (Alexander's choice of October): sensors in January, April and July 2024 vs October 2024")
import zipfile  # noqa: E402

from sources import zone  # noqa: E402


def month_means(t, month):
    counts, where = fetch.sensors(t, month)
    with zipfile.ZipFile(counts) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), sep=";", usecols=["id", "intensidad", "error"], dtype={"error": str})
    d = d[d.error.str.strip().eq("N") & (d.intensidad >= 0)]
    loc = pd.read_csv(where, sep=";", encoding="latin-1", usecols=["id", "utm_x", "utm_y"]).drop_duplicates("id").set_index("id")
    s = d.groupby("id").intensidad.mean().to_frame("veh").join(loc, how="inner")
    s["zx"], s["zy"] = zone(s.utm_x, s.utm_y)
    return s


octo = month_means(2024, 10)
zo = octo.groupby(["zx", "zy"]).veh.sum()
for month in (1, 4, 7):
    m = month_means(2024, month)
    both = octo.veh.to_frame("oct").join(m.veh.rename("other"), how="inner")
    zm = m.groupby(["zx", "zy"]).veh.sum()
    zz = zo.to_frame("oct").join(zm.rename("other"), how="inner")
    print(f"   {fetch.MONTHS[month - 1]:8s} sensors in both {len(both):,}: correlation of log volume with October {np.log1p(both).corr().iat[0, 1]:.3f} "
          f"(rank {both.corr('spearman').iat[0, 1]:.3f}); per zone {np.log1p(zz).corr().iat[0, 1]:.3f}; "
          f"volume vs October {both.other.sum() / both.oct.sum():.2f}x")

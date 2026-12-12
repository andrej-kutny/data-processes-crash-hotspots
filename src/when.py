"""WHEN layer: in which hours should the patrols in the listed zones be? Run after features.py.

  1. Time windows: the two-hour slots of the week at or above p33 of crashes per slot in the past 3 years (all but the
     quietest third, ~56 slots). Checked on the next year: share of KSI crashes inside them vs their share of the hours (chance).
  2. Weather, day by day: Poisson regression of the KSI crashes of each day in Madrid on calendar, calendar + weather
     today, and + weather of the last 7/14 days. Rolling by year: train on earlier years, test on the next. 2020 left out.
  3. Weather, hour by hour: crashes and KSI crashes in rainy hours vs dry hours of the same hour, weekday and month.

    python src/when.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fetch
from features import load_crashes

DATA = Path(__file__).resolve().parents[1] / "data"
FIXED = ["01-01", "01-06", "05-01", "05-02", "05-15", "08-15", "10-12", "11-01", "11-09", "12-06", "12-08", "12-25"]
# ponytail: Madrid holidays hardcoded (national + regional + local), Easter Thu/Fri computed; shifted holidays ignored


def daily_weather():
    w = pd.read_csv(fetch.weather(), parse_dates=["time"])
    w["fog"] = w.weather_code.isin([45, 48])
    d = w.groupby(w.time.dt.normalize()).agg(
        rain_mm=("precipitation", "sum"), snow_cm=("snowfall", "sum"), rain_hours=("precipitation", lambda s: (s >= 0.1).sum()),
        tmax=("temperature_2m", "max"), tmin=("temperature_2m", "min"), humidity=("relative_humidity_2m", "mean"),
        wind=("wind_speed_10m", "max"), fog=("fog", "max"))
    wet = d.rain_mm >= 1
    dry_run = (~wet).groupby(wet.cumsum()).cumsum()  # dry days in a row up to today
    return d.assign(
        rainy=wet, heavy_rain=d.rain_mm >= 10, snow=d.snow_cm > 0, hot=d.tmax >= 35, frost=d.tmin <= 0,
        first_rain=wet & (dry_run.shift(1) >= 7),  # rain after a week or more of dry roads
        rain_7d=d.rain_mm.rolling(7).sum().shift(1), rain_14d=d.rain_mm.rolling(14).sum().shift(1),
        tmax_7d=d.tmax.rolling(7).mean().shift(1),
    ).astype(float)


def table():
    c = load_crashes()
    c["day"] = pd.to_datetime(c.fecha, format="%d/%m/%Y")
    n = c.groupby("day").agg(ksi=("ksi", "sum"), crashes=("ksi", "size"))
    d = daily_weather().join(n, how="inner").dropna()
    hol = {pd.Timestamp(f"{y}-{md}") for y in range(2019, 2027) for md in FIXED}
    hol |= {pd.Timestamp(easter(y)) - pd.Timedelta(days=k) for y in range(2019, 2027) for k in (2, 3)}
    d["holiday"] = d.index.isin(hol).astype(float)
    d["year"] = d.index.year
    cal = pd.get_dummies(pd.DataFrame({"dow": d.index.day_of_week, "month": d.index.month}, index=d.index).astype(str), dtype=float)
    return d[d.year != 2020].join(cal)


DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def slot(c):
    """Two-hour slot of the week, 0-83 (Mon 00-02h = 0)."""
    return pd.to_datetime(c.fecha, format="%d/%m/%Y").dt.day_of_week * 12 + c.hora.str.split(":").str[0].astype(int) // 2


def ranking(c):
    """Every two-hour slot of the week, busiest first: crashes, share of crashes (= expected share of next year's KSI
    crashes, validated in plots.py), cumulative share, and percentile = share of the other slots it is at least as busy as (/84)."""
    n = slot(c).value_counts().reindex(range(84), fill_value=0).sort_values(ascending=False, kind="stable")
    return pd.DataFrame({"crashes": n, "share": n / n.sum(), "cum_share": n.cumsum() / n.sum(), "percentile": (n.rank(method="max") - 1) / 84})


Q = 1 / 3  # default cut: patrol windows = slots at or above p33, i.e. all but the quietest third of the week


def windows(c, q=Q):
    """Patrol windows: slots at or above the q-th percentile of crashes per slot (default p33: ~56 slots; ties included).
    A rule, not a budget: plots.py (time_windows_curve.png) shows what more or fewer slots buy."""
    r = ranking(c)
    return r.index[r.percentile >= q].tolist()


def describe(slots):
    """Slots as readable hours, consecutive slots merged: 'Mon 08-22h; Tue 08-24h; ...'."""
    out = []
    for d in range(7):
        runs = []
        for h in sorted(s % 12 for s in slots if s // 12 == d):
            if runs and h == runs[-1][1] + 1:
                runs[-1][1] = h
            else:
                runs.append([h, h])
        if runs:
            out.append(f"{DAYS[d]} " + ", ".join(f"{2 * a:02d}-{2 * b + 2:02d}h" for a, b in runs))
    return "; ".join(out)


CAL = lambda d: [c for c in d if c.startswith(("dow_", "month_"))] + ["holiday"]
WEATHER_NOW = ["rain_mm", "rainy", "heavy_rain", "first_rain", "snow", "fog", "tmax", "tmin", "hot", "frost", "wind", "humidity"]
WEATHER_PAST = ["rain_7d", "rain_14d", "tmax_7d"]

if __name__ == "__main__":
    c = load_crashes()
    c["slot"] = slot(c)
    zy = pd.read_csv(DATA / "processed" / "zone_year.csv")
    print(f"1) TIME WINDOWS: slots at or above p{Q:.0%} of crashes per slot, from the past 3 years' crashes".replace("%", ""))
    for yr in range(2022, 2026):
        w = windows(c[c.year.between(yr - 2, yr)])
        nxt = c[(c.year == yr + 1) & c.ksi]
        top = zy[zy.year == yr].nlargest(100, "crashes_1y")[["zx", "zy"]]
        inz = nxt.merge(top, on=["zx", "zy"])
        # alternative: each zone its own windows, from its past crashes smoothed towards the city profile
        past = c[c.year.between(yr - 2, yr)]
        city = past.slot.value_counts().reindex(range(84), fill_value=0)
        own = past.merge(top, on=["zx", "zy"]).groupby(["zx", "zy", "slot"]).size()
        per_zone = np.mean([s_ in (own.get((a, b), pd.Series(dtype=float)).reindex(range(84), fill_value=0)
                                   + 20 * city / city.sum()).nlargest(len(w)).index for a, b, s_ in zip(inz.zx, inz.zy, inz.slot)])
        print(f"   {yr + 1}: {nxt.slot.isin(w).mean():.0%} of all KSI crashes ({len(nxt)}) and {inz.slot.isin(w).mean():.0%} of those in"
              f" today's top-100 zones ({len(inz)}) fall in the {len(w)} windows; per-zone windows {per_zone:.0%}; chance = {len(w) / 84:.0%};"
              f" windows from the previous year only: {nxt.slot.isin(windows(c[c.year == yr])).mean():.0%}")
    print("   windows from 2023-2025:", describe(windows(c[c.year.between(2023, 2025)])))

    d = table()
    print("\n2) WEATHER, DAY BY DAY")
    sets = {"calendar": CAL(d), "+ weather today": CAL(d) + WEATHER_NOW, "+ weather today + last 7/14 days": CAL(d) + WEATHER_NOW + WEATHER_PAST}
    for target in ["ksi", "crashes"]:
        print(f"\nTARGET: {target} per day   (mean {d[target].mean():.1f}); deviance explained vs the yearly mean, test year never seen")
        rows = {}
        for year in range(2022, 2027):
            tr, te = d.year < year, d.year == year
            base = np.full(te.sum(), d.loc[tr, target].mean())
            dev0 = mean_poisson_deviance(d.loc[te, target], base)
            for name, cols in sets.items():
                m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-2, max_iter=1000)).fit(d.loc[tr, cols], d.loc[tr, target])
                rows.setdefault(name, {})[year] = 1 - mean_poisson_deviance(d.loc[te, target], m.predict(d.loc[te, cols])) / dev0
        print(pd.DataFrame(rows).T.map("{:+.1%}".format).rename(columns={2026: "2026 (Jan-Sep)"}).to_string())
        # effect sizes, fitted on all years: rate ratio for a rainy day etc.
        m = PoissonRegressor(alpha=1e-4, max_iter=3000).fit(d[CAL(d) + WEATHER_NOW], d[target])
        coef = pd.Series(m.coef_, CAL(d) + WEATHER_NOW)
        print("rate ratios (all years):", ", ".join(f"{k} {np.exp(coef[k]):.2f}" for k in ["rainy", "heavy_rain", "first_rain", "snow", "fog", "hot", "holiday"]))

    print("\n3) WEATHER, HOUR BY HOUR: rainy hours (>= 0.5 mm) vs dry hours of the same hour, weekday and month (2020 left out)")
    w = pd.read_csv(fetch.weather(), parse_dates=["time"]).set_index("time")
    c = c[c.year != 2020]
    when_ = pd.to_datetime(c.fecha, format="%d/%m/%Y") + pd.to_timedelta(c.hora.str.split(":").str[0].astype(int), unit="h")
    h = w[w.index.year != 2020].join(c.groupby(when_).agg(crashes=("ksi", "size"), ksi=("ksi", "sum"))).fillna({"crashes": 0, "ksi": 0})
    h["wet"] = h.precipitation >= 0.5
    h["cell"] = h.index.hour * 10000 + h.index.day_of_week * 100 + h.index.month
    for target in ["crashes", "ksi"]:
        g = h.groupby(["cell", "wet"])[target].mean().unstack().dropna()
        n_wet = h[h.wet].groupby("cell").size().reindex(g.index)
        print(f"   {target}: rainy hours have {(g[True] * n_wet).sum() / (g[False] * n_wet).sum():.2f}x the rate of comparable dry hours")
    print(f"   rainy hours are {h.wet.mean():.1%} of all hours and hold {int(h.ksi[h.wet].sum())} of {int(h.ksi.sum())} KSI crashes")
    rain = d.rainy == 1
    print(f"\nRainy days (>=1 mm): {rain.mean():.0%} of days. Crashes/day {d.crashes[rain].mean():.1f} vs dry {d.crashes[~rain].mean():.1f};"
          f" KSI/day {d.ksi[rain].mean():.2f} vs dry {d.ksi[~rain].mean():.2f}")

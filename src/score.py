"""Prototype of the delivered list (WP4): rank every zone for the next 12 months from the latest data. Run after tune.py.

  - Features: the same as in training, on 12-month windows ending at the last month in the crash files
    (crash dates are shifted so that window ends on 31 Dec of a "year"; build() is reused unchanged).
  - Model: the chosen model, trained on every feature year whose full next year is known (2021-2024).
  - When: every two-hour slot of the week ranked by crashes in the past 3 years; patrol windows = slots at or above p33 (when.Q)
    (validated in when.py and plots.py).
Writes data/processed/list_<yyyy-mm>.csv (all ranked zones), slots_<yyyy-mm>.csv (all 84 slots ranked) and
list_<yyyy-mm>.html (map of the top 100).

    python src/score.py
"""
import json

import pandas as pd

import fetch
from common import DATA, TOP, X, chosen, crashes, t, y
from features import build, design
from sources import to_lonlat
from when import DAYS, Q, describe, ranking, windows

model, cols, spec = chosen()
date = pd.to_datetime(crashes.fecha, format="%d/%m/%Y")
cut = date.max()
shift = 12 - cut.month  # e.g. data to September: shift 3 months, so Oct-Sep becomes one "year"
c = crashes.assign(year=(date + pd.DateOffset(months=shift)).dt.year)
now = build(c, {cut.year: "score"})
ctx = pd.read_csv(DATA / "processed" / "zone_context.csv")
now = now.merge(ctx[ctx.year == cut.year], on=["zx", "zy", "year"], how="left").fillna({k: 0 for k in ctx.columns})
Xn = design(now).reindex(columns=X.columns, fill_value=0)

full = (t.year <= 2024).values  # feature year 2025 only has Jan-Sep 2026 as target
model.fit(X.loc[full, cols], y[full])
now["expected_ksi_12m"] = model.predict(Xn[cols])
now["rank"] = now.expected_ksi_12m.rank(ascending=False, method="first").astype(int)
now["rank_today"] = now.crashes_1y.rank(ascending=False, method="first").astype(int)  # today's method: crashes, last 12 months
recent = c[c.year >= cut.year - 2]
names = recent.groupby(["zx", "zy"]).place.agg(lambda s: s.mode().iat[0])
now["street"] = [names.get((a, b), "?") for a, b in zip(now.zx, now.zy)]

ref = pd.read_csv(fetch.junctions(), sep=";")
lon, lat = to_lonlat((now.zx + 0.5) * 250, (now.zy + 0.5) * 250, ref)
now["lon"], now["lat"] = lon.round(5), lat.round(5)
out = now.sort_values("rank")[["rank", "rank_today", "street", "district", "expected_ksi_12m", "crashes_1y", "ksi_1y",
                                "crashes_3y", "motorbike_share", "signals", "zx", "zy", "lon", "lat"]]
stamp = f"{cut:%Y-%m}"
# delivery checks (memo 2.6), before anything is written: a broken list never replaces the last good one
assert len(out) >= TOP and out.expected_ksi_12m.head(TOP).gt(0).all() and out.street.head(TOP).ne("?").all(), "delivery check: top list incomplete"
out.to_csv(DATA / "processed" / f"list_{stamp}.csv", index=False, float_format="%.4g")

last3 = crashes[date > cut - pd.DateOffset(years=3)]
slots = windows(last3)
r = ranking(last3)
r = pd.DataFrame({"rank": range(1, 85), "day": [DAYS[s // 12] for s in r.index], "hours": [f"{2 * (s % 12):02d}-{2 * (s % 12) + 2:02d}h" for s in r.index],
                  "crashes_3y": r.crashes, "expected_ksi_12m": r.share * last3.ksi.sum() / 3, "share": r.share,
                  "cum_share": r.cum_share, "percentile": r.percentile, "window": r.index.isin(slots)})
assert len(r) == 84 and r.window.any(), "delivery check: slot ranking incomplete"
r.to_csv(DATA / "processed" / f"slots_{stamp}.csv", index=False, float_format="%.4g")
when_txt = describe(slots)

top = out.head(TOP)
new = (top.rank_today > TOP).sum()
print(f"Data to {cut:%d %b %Y}; ranking for the next 12 months. Model: {spec['family']} {spec['params']}, {len(cols)} columns.")
print(f"Top {TOP}: expected {top.expected_ksi_12m.sum():.0f} KSI crashes; {new} zones not on today's list.\n")
print(top.head(20)[["rank", "rank_today", "street", "district", "expected_ksi_12m", "crashes_1y", "ksi_1y"]].round(2).to_string(index=False))
print(f"\nPatrol windows (slots at or above p{100 * Q:.0f} of crashes per slot, past 3 years: {len(slots)} of 84 = {len(slots) / 84:.0%} of "
      f"the week, {r.share[r.window].sum():.0%} of crashes): {when_txt}")
print("\nAll 84 slots, busiest first (the same in slots_*.csv):")
print(r.round(3).to_string(index=False))

# map of the top 100
rect = lambda r: [[float(v[0]) for v in to_lonlat([r.zx * 250 + dx], [r.zy * 250 + dy], ref)][::-1] for dx, dy in ((0, 0), (250, 250))]
feats = [{"b": rect(r), "rank": int(r["rank"]), "today": int(r.rank_today), "street": r.street, "district": r.district,
          "exp": round(float(r.expected_ksi_12m), 2), "c1": int(r.crashes_1y), "k1": int(r.ksi_1y)} for _, r in top.iterrows()]
html = (DATA.parent / "src" / "map_template.html").read_text()
html = html.replace("__DATA__", json.dumps(feats, ensure_ascii=False)).replace("__TITLE__", f"Zones to patrol, next 12 months (data to {cut:%d %b %Y})") \
           .replace("__WHEN__", when_txt)
(DATA / "processed" / f"list_{stamp}.html").write_text(html, encoding="utf-8")
print(f"\n-> data/processed/list_{stamp}.csv, slots_{stamp}.csv, list_{stamp}.html")

"""Prototype of the delivered list (WP4): rank every zone for the next 12 months from the latest data. Run after tune.py.

  - Features: the same as in training, on 12-month windows ending at the last month in the crash files
    (crash dates are shifted so that window ends on 31 Dec of a "year"; build() is reused unchanged).
  - Model: the chosen model, trained on every feature year whose full next year is known (2021-2024).
  - When: the 2-hour weekly windows that held most crashes in the past 3 years (validated in when.py).
Writes data/processed/list_<yyyy-mm>.csv (all ranked zones) and list_<yyyy-mm>.html (map of the top 100).

    python src/score.py
"""
import json

import numpy as np
import pandas as pd

import fetch
from common import DATA, TOP, X, chosen, crashes, t, y
from features import build, design
from sources import to_lonlat
from when import DAYS, windows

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
out.to_csv(DATA / "processed" / f"list_{stamp}.csv", index=False, float_format="%.4g")

slots = windows(crashes[date > cut - pd.DateOffset(years=3)])
when_txt = "; ".join(f"{DAYS[d]} {', '.join(f'{2 * s:02d}-{2 * s + 2:02d}h' for s in sorted(g))}"
                     for d, g in pd.Series(slots).groupby(np.array(slots) // 12).apply(lambda g: list(g % 12)).items())

top = out.head(TOP)
new = (top.rank_today > TOP).sum()
print(f"Data to {cut:%d %b %Y}; ranking for the next 12 months. Model: {spec['family']} {spec['params']}, {len(cols)} columns.")
print(f"Top {TOP}: expected {top.expected_ksi_12m.sum():.0f} KSI crashes; {new} zones not on today's list.\n")
print(top.head(20)[["rank", "rank_today", "street", "district", "expected_ksi_12m", "crashes_1y", "ksi_1y"]].round(2).to_string(index=False))
print(f"\nPatrol windows (25% of the week's hours, ~1/3 of KSI crashes): {when_txt}")

# map of the top 100
rect = lambda r: [[float(v[0]) for v in to_lonlat([r.zx * 250 + dx], [r.zy * 250 + dy], ref)][::-1] for dx, dy in ((0, 0), (250, 250))]
feats = [{"b": rect(r), "rank": int(r["rank"]), "today": int(r.rank_today), "street": r.street, "district": r.district,
          "exp": round(float(r.expected_ksi_12m), 2), "c1": int(r.crashes_1y), "k1": int(r.ksi_1y)} for _, r in top.iterrows()]
html = (DATA.parent / "src" / "map_template.html").read_text()
html = html.replace("__DATA__", json.dumps(feats, ensure_ascii=False)).replace("__TITLE__", f"Zones to patrol, next 12 months (data to {cut:%d %b %Y})") \
           .replace("__WHEN__", when_txt)
(DATA / "processed" / f"list_{stamp}.html").write_text(html, encoding="utf-8")
print(f"\n-> data/processed/list_{stamp}.csv, list_{stamp}.html")

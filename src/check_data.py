"""Load tests on the raw crash files (WP2 quality tests, memo 2.6). Runs right after fetch.py; any failure stops the run.

  - every row has a case number, and every row of a case has the same date, hour, place and crash type
  - each file holds only its own year
  - coordinates inside Madrid; at most 1% of crashes without coordinates (those are dropped later)
  - only known codes for injury, person type and alcohol/drug tests: a new code must be mapped first
  - crashes per month in the latest year within ±20% of the same month a year before

    python src/check_data.py
"""
import sys

import pandas as pd

import fetch

KNOWN = {  # every value seen in the 2019-2026 files ("NULL" until 2023, blank from 2024)
    "cod_lesividad": {"", "NULL", "1", "2", "3", "4", "5", "6", "7", "14", "77"},
    "tipo_persona": {"NULL", "Conductor", "Pasajero", "Peatón", "Peatón (atropello sc)"},
    "positiva_alcohol": {"", "NULL", "N", "S"},
    "positiva_droga": {"", "NULL", "1"},
}
X, Y = (420_000, 460_000), (4_460_000, 4_500_000)  # Madrid municipality, UTM 30N (m)

rows = pd.concat(pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False).assign(file=f.stem)
                 for f in fetch.crashes())
rows.columns = [c.replace("ó", "o") for c in rows.columns]
num = lambda s: pd.to_numeric(s.str.replace(",", "."), errors="coerce")
rows["x"], rows["y"] = num(rows.coordenada_x_utm), num(rows.coordenada_y_utm)
rows["date"] = pd.to_datetime(rows.fecha, format="%d/%m/%Y")
crash = rows.drop_duplicates("num_expediente")
located = crash[crash.x > 0]

monthly = crash.date.dt.to_period("M").value_counts().sort_index()
change = (monthly / monthly.shift(12) - 1)[lambda s: s.index.year == s.index.year.max()]

checks = [
    ("case number on every row", rows.num_expediente.ne("").all(), f"{rows.num_expediente.eq('').sum()} rows without"),
    ("same details on every row of a case",
     (rows.groupby("num_expediente")[["fecha", "hora", "coordenada_x_utm", "tipo_accidente"]].nunique() <= 1).all().all(), ""),
    ("each file holds only its own year", (rows.date.dt.year.astype(str) == rows.file).all(),
     f"{(rows.date.dt.year.astype(str) != rows.file).sum()} rows in the wrong file"),
    ("coordinates inside Madrid", (located.x.between(*X) & located.y.between(*Y)).all(),
     f"{(~(located.x.between(*X) & located.y.between(*Y))).sum()} crashes outside"),
    ("at most 1% of crashes without coordinates", len(located) >= 0.99 * len(crash), f"{len(crash) - len(located)} of {len(crash)}"),
    *[(f"known {col} codes", rows[col].isin(ok).all(), f"new: {sorted(set(rows[col]) - ok)}") for col, ok in KNOWN.items()],
    ("crashes per month within ±20% of a year before", change.abs().le(0.2).all(),
     ", ".join(f"{p}: {v:+.0%}" for p, v in change.items() if abs(v) > 0.2)),
]
for name, ok, detail in checks:
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f" ({detail})"))
print(f"{len(rows):,} rows, {len(crash):,} crashes, {crash.date.min():%d %b %Y} to {crash.date.max():%d %b %Y}")
if not all(ok for _, ok, _ in checks):
    sys.exit("check_data: a load test failed; fix the data or map the new code before rebuilding the list")

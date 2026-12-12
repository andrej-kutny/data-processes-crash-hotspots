"""Build the zone x year feature table and target for WP3.

One row = one 250 m zone at the end of year t.
Features use only crashes up to 31 Dec of year t; the target is year t+1.

    python src/features.py        # reads data/raw/crashes/<year>.csv, writes data/processed/zone_year.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

import fetch

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "processed" / "zone_year.csv"
ZONE_M = 250
SPLIT = {2021: "train", 2022: "train", 2023: "validation", 2024: "test", 2025: "extra (2026 Jan-Sep)"}

SHARES = ["pedestrian", "motorbike", "bike_scooter", "night", "weekend", "junction", "highway", "alcohol_drugs"]


def load_crashes():
    """One row per crash (num_expediente) from the 2019+ files."""
    rows = pd.concat(
        pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
        for f in fetch.crashes()  # downloaded if missing
    )
    rows.columns = [c.replace("ó", "o") for c in rows.columns]
    num = lambda s: pd.to_numeric(s.str.replace(",", "."), errors="coerce")  # 2026 uses decimal commas
    veh = rows.tipo_vehiculo
    rows = rows.assign(
        x=num(rows.coordenada_x_utm), y=num(rows.coordenada_y_utm),
        ksi=rows.cod_lesividad.isin(["3", "4"]), fatal=rows.cod_lesividad.eq("4"),
        motorbike=veh.str.contains("Moto|Ciclomotor"),
        bike_scooter=veh.str.contains("Bicicleta|Ciclo$|VMU|Patinete"),
        alcohol_drugs=(rows.positiva_alcohol == "S") | (rows.positiva_droga == "1"),
    )
    c = rows.groupby("num_expediente").agg(
        fecha=("fecha", "first"), hora=("hora", "first"), x=("x", "first"), y=("y", "first"),
        district=("distrito", "first"), kind=("tipo_accidente", "first"), place=("localizacion", "first"),
        ksi=("ksi", "max"), fatal=("fatal", "max"), motorbike=("motorbike", "max"), bike_scooter=("bike_scooter", "max"),
        alcohol_drugs=("alcohol_drugs", "max"), weather=("estado_meteorologico", "first"),  # as reported by the police
    )
    c = c[c.x > 400_000]  # drops missing and (0, 0) coordinates
    date = pd.to_datetime(c.fecha, format="%d/%m/%Y")
    hour = c.hora.str.split(":").str[0].astype(int)
    return c.assign(
        year=date.dt.year,
        zx=(c.x // ZONE_M).astype(int), zy=(c.y // ZONE_M).astype(int),
        pedestrian=c.kind.eq("Atropello a persona"),
        night=hour < 7,
        weekend=date.dt.day_of_week >= 5,
        junction=c.place.str.contains(" / "),
        highway=c.place.str.contains(r"^(?:AUTOV|CTRA)\.|M-?30", regex=True),
    )


COUNTS = ["crashes_1y", "crashes_3y", "ksi_1y", "ksi_3y", "nbr_crashes_3y", "nbr_ksi_3y",
          "traffic_sum", "traffic_max", "nbr_traffic_sum", "signals", "sensor_traffic", "nbr_sensor_traffic", "sensors"]
OSM = ["road_m_fast", "road_m_main", "road_m_local", "road_m_pedestrian",
       "crossings", "bus_stops", "schools", "bars", "metro_entrances"]  # from sources.py
COUNTS += OSM


def design(t):
    """Model inputs from zone_year: logs for skewed counts, district as dummies. Same for every script."""
    X = pd.get_dummies(t.drop(columns=["zx", "zy", "year", "split", "target_ksi_next"]), columns=["district"], dtype=float)
    cols = [c for c in COUNTS if c in X]
    X[cols] = np.log1p(X[cols])
    X["trend"] = np.sign(X.trend) * np.log1p(X.trend.abs())
    return X


def build(c, years=SPLIT):
    """Zone x year table for each feature year in `years` (dict year -> split label)."""
    per_year = c.groupby(["zx", "zy", "year"]).agg(
        crashes=("ksi", "size"), ksi=("ksi", "sum"), **{s: (s, "sum") for s in SHARES}
    )
    grid = per_year.unstack("year", fill_value=0)  # zone x (measure, year)

    tables = []
    for t, split in years.items():
        district = c[c.year <= t].groupby(["zx", "zy"]).district.agg(lambda s: s.mode().iat[0])  # no future rows
        win = [t - 2, t - 1, t]
        sum3 = lambda m: grid[m][win].sum(axis=1)
        f = pd.DataFrame({
            "year": t, "split": split,
            "crashes_1y": grid["crashes"][t], "crashes_3y": sum3("crashes"),
            "ksi_1y": grid["ksi"][t], "ksi_3y": sum3("ksi"),
            "trend": grid["crashes"][t] - grid["crashes"][t - 1],
        })
        for s in SHARES:
            f[f"{s}_share"] = sum3(s) / f.crashes_3y.clip(lower=1)
        # neighbours: the 8 surrounding zones, 3-year totals
        nb = pd.DataFrame({"crashes_3y": f.crashes_3y, "ksi_3y": f.ksi_3y})
        zx, zy = (nb.index.get_level_values(i) for i in (0, 1))
        shifted = [nb.set_axis(pd.MultiIndex.from_arrays([zx + dx, zy + dy]))
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        nsum = pd.concat(shifted).groupby(level=[0, 1]).sum().reindex(f.index, fill_value=0)
        f["nbr_crashes_3y"], f["nbr_ksi_3y"] = nsum.crashes_3y, nsum.ksi_3y
        f["district"] = district.reindex(f.index)
        f["target_ksi_next"] = grid["ksi"].get(t + 1, np.nan)  # unknown when scoring the latest year
        tables.append(f[f.crashes_3y > 0])  # zones with no crash in 3 years are not ranked
    return pd.concat(tables).reset_index().rename(columns={"level_0": "zx", "level_1": "zy"})


def with_context(t):
    """zone_year + traffic and junctions from sources.py (data/processed/zone_context.csv). Zones without either get 0."""
    ctx = pd.read_csv(DATA / "processed" / "zone_context.csv")
    return t.merge(ctx, on=["zx", "zy", "year"], how="left").fillna({c: 0 for c in ctx.columns})


if __name__ == "__main__":
    crashes = load_crashes()
    table = build(crashes)
    table.to_csv(OUT, index=False)
    print(f"{len(table):,} rows -> {OUT.name}")
    print(table.groupby("split", sort=False).agg(
        zones=("zx", "size"), ksi_next=("target_ksi_next", "sum"),
        zones_with_ksi=("target_ksi_next", lambda s: (s > 0).mean().round(3))))
    # how many next-year KSI crashes land outside the ranked zones
    for t in SPLIT:
        nxt = crashes[(crashes.year == t + 1) & crashes.ksi]
        ranked = set(zip(*[table.loc[table.year == t, k] for k in ("zx", "zy")]))
        print(t + 1, f"KSI crashes in ranked zones: {pd.Series(list(zip(nxt.zx, nxt.zy))).isin(ranked).mean():.1%}")

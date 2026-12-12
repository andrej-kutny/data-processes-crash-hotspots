"""Context from outside the crash records, per 250 m zone -> data/processed/zone_context.csv. Run before cv.py.

  - Traffic: "Intensidad media diaria anual por tramos" 2019 (datos.madrid.es, 203962): vehicles per day on ~2,000
    measured street segments. 2019 = last full pre-COVID year, known before every feature year we use (2021+).
  - Signalised junctions: "Cruces semaforizados" (datos.madrid.es, 300275), with installation date,
    so each feature year only counts junctions installed by 31 Dec of that year.
  - OpenStreetMap: road length by type, crossings, bus stops, schools, bars, metro entrances (Geofabrik, ODbL).
    Feature year t reads the snapshot of 1 Jan t+1, so it only sees the map as it was on 31 Dec t.
  - Traffic sensors: "Histórico de datos del tráfico desde 2013" (datos.madrid.es, 208627), 15-minute counts per sensor,
    in SENSOR_MONTHS of each feature year (October: a normal month, known before 31 Dec; see FINDINGS.md), placed in
    zones with that month's "Ubicación de los puntos de medida" (202468). Unlike the 2019 map, this changes every year.
Raw files come from fetch.py (downloaded if missing).

    python src/sources.py      # then tune.py
"""
import re
import zipfile
from pathlib import Path

import numpy as np
import osmium
import pandas as pd

import fetch
from fetch import SENSOR_MONTHS, YEARS

DATA = Path(__file__).resolve().parents[1] / "data"
ROADS = {"fast": ("motorway", "trunk"), "main": ("primary", "secondary"),
         "local": ("tertiary", "unclassified", "residential", "living_street"), "pedestrian": ("pedestrian",)}
ROAD = {v: k for k, vs in ROADS.items() for v in vs} | {f"{v}_link": k for k, vs in ROADS.items() for v in vs}
POINTS = {("highway", "crossing"): "crossings", ("highway", "bus_stop"): "bus_stops", ("amenity", "school"): "schools",
          ("amenity", "bar"): "bars", ("amenity", "pub"): "bars", ("amenity", "nightclub"): "bars",
          ("railway", "subway_entrance"): "metro_entrances"}
BOX = (-3.90, 40.30, -3.50, 40.65)  # Madrid city; the file covers the whole region


def imd_points():
    kml = fetch.imd().read_text(encoding="latin-1")
    pts = re.findall(r"name='IMD ANUAL'>\s*([\d,.]+)\s*<.*?<coordinates>([-\d.]+),([-\d.]+)", kml, re.S)
    return pd.DataFrame(pts, columns=["imd", "lon", "lat"]).apply(lambda s: pd.to_numeric(s.str.replace(",", ".")))


def _fit(a, b, src, dst):
    """Quadratic map src -> dst, fitted on the junctions file, which has both lon/lat and UTM. Error well under 1 m over Madrid.
    ponytail: avoids a projection library; only valid inside the city box."""
    A = lambda u, v: np.column_stack([np.ones_like(u), u, v, u * v, u ** 2, v ** 2])
    coef, *_ = np.linalg.lstsq(A(src[0].values, src[1].values), dst.values, rcond=None)
    out = A(np.asarray(a, float), np.asarray(b, float)) @ coef
    return out[:, 0], out[:, 1]


def to_utm(lon, lat, ref):
    return _fit(lon, lat, (ref.longitud, ref.latitud), ref[["utm_x", "utm_y"]])


def to_lonlat(x, y, ref):
    return _fit(x, y, (ref.utm_x, ref.utm_y), ref[["longitud", "latitud"]])


def osm_zones(path, ref):
    """Per zone: metres of road by type and counts of points of interest, from one OSM snapshot."""
    segs, pts = [], []
    inside = lambda lon, lat: BOX[0] < lon < BOX[2] and BOX[1] < lat < BOX[3]
    for o in osmium.FileProcessor(str(path)).with_locations().with_filter(osmium.filter.KeyFilter("highway", "amenity", "railway")):
        kind = next((v for (k, val), v in POINTS.items() if o.tags.get(k) == val), None)
        if o.is_node():
            if kind and inside(o.lon, o.lat):
                pts.append((o.lon, o.lat, kind))
        elif o.is_way():
            ll = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
            if not ll or not inside(*ll[0]):
                continue
            if kind:  # schools and bars are often drawn as areas: use their centre
                pts.append((*np.mean(ll, axis=0), kind))
            if (road := ROAD.get(o.tags.get("highway"))) and len(ll) > 1:
                segs += [(*a, *b, road) for a, b in zip(ll, ll[1:])]
    s = pd.DataFrame(segs, columns=["lon1", "lat1", "lon2", "lat2", "road"])
    x1, y1 = to_utm(s.lon1.values, s.lat1.values, ref)
    x2, y2 = to_utm(s.lon2.values, s.lat2.values, ref)
    s["m"] = np.hypot(x2 - x1, y2 - y1)
    s["zx"], s["zy"] = zone((x1 + x2) / 2, (y1 + y2) / 2)  # ponytail: a segment counts in the zone of its midpoint
    p = pd.DataFrame(pts, columns=["lon", "lat", "kind"])
    p["zx"], p["zy"] = zone(*to_utm(p.lon.values, p.lat.values, ref))
    roads = s.pivot_table(index=["zx", "zy"], columns="road", values="m", aggfunc="sum").add_prefix("road_m_")
    return pd.concat([roads, p.groupby(["zx", "zy", "kind"]).size().unstack()], axis=1).fillna(0)


def sensors():
    """Mean vehicles/hour per sensor, year and month, from valid 15-minute readings (error = N), with its zone that month.
    Cached in data/processed/ (each raw month is ~750 MB unzipped and takes ~5 s to read); delete the cache to rebuild."""
    out = DATA / "processed" / f"sensors_months_{'-'.join(map(str, SENSOR_MONTHS))}.csv"
    if out.exists():
        return pd.read_csv(out)
    rows = []
    for t in YEARS:
        for month in SENSOR_MONTHS:
            counts, where = fetch.sensors(t, month)
            with zipfile.ZipFile(counts) as z:
                parts = []
                for ch in pd.read_csv(z.open(z.namelist()[0]), sep=";", usecols=["id", "intensidad", "error"], dtype=str, chunksize=2_000_000):
                    v = pd.to_numeric(ch.intensidad, errors="coerce")
                    ok = ch.error.str.strip().eq("N") & (v >= 0)
                    parts.append(v[ok].groupby(ch.id[ok].astype(int)).agg(["sum", "count"]))
            s = pd.concat(parts).groupby(level=0).sum()
            loc = pd.read_csv(where, sep=";", encoding="latin-1", usecols=["id", "utm_x", "utm_y"]).drop_duplicates("id")
            s = loc.merge(s.reset_index(names="id"), on="id")  # sensors without a location that month are dropped
            s["zx"], s["zy"] = zone(s.utm_x, s.utm_y)
            rows.append(s.assign(year=t, month=month, veh_hour=s["sum"] / s["count"], readings=s["count"])
                        [["id", "year", "month", "veh_hour", "readings", "zx", "zy"]])
            print(f"   sensors {month:02d}-{t}: {len(s):,} located, {s['count'].sum():,} valid readings")
    pd.concat(rows).to_csv(out, index=False)
    return pd.read_csv(out)


def zone(x, y):
    return (x // 250).astype(int), (y // 250).astype(int)


def neighbours(s):
    """Sum of a zone-indexed series over the 8 surrounding zones."""
    zx, zy = s.index.get_level_values(0), s.index.get_level_values(1)
    shifted = [s.set_axis(pd.MultiIndex.from_arrays([zx + dx, zy + dy])) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    return pd.concat(shifted).groupby(level=[0, 1]).sum()


if __name__ == "__main__":
    j = pd.read_csv(fetch.junctions(), sep=";", encoding="utf-8")
    j["zx"], j["zy"] = zone(j.utm_x, j.utm_y)
    j["installed"] = pd.to_datetime(j.fecha_inst, format="%d/%m/%Y", errors="coerce").dt.year.fillna(1900)

    p = imd_points()
    x, y = to_utm(p.lon.values, p.lat.values, j)
    p["zx"], p["zy"] = zone(x, y)
    traffic = p.groupby(["zx", "zy"]).imd.agg(traffic_sum="sum", traffic_max="max", traffic_points="size")
    traffic = traffic.reindex(traffic.index.union(neighbours(traffic.traffic_sum).index), fill_value=0)
    traffic["nbr_traffic_sum"] = neighbours(traffic.traffic_sum).reindex(traffic.index, fill_value=0)

    sen = sensors()
    rows = []
    for t in YEARS:
        per_month = sen[sen.year == t].groupby(["month", "zx", "zy"]).veh_hour.agg(["sum", "size"])
        st = per_month.groupby(level=["zx", "zy"]).mean().set_axis(["sensor_traffic", "sensors"], axis=1)  # mean over months
        st = st.reindex(st.index.union(neighbours(st.sensor_traffic).index), fill_value=0)
        st["nbr_sensor_traffic"] = neighbours(st.sensor_traffic).reindex(st.index, fill_value=0)
        sig = j[j.installed <= t].groupby(["zx", "zy"]).size().rename("signals")
        osm = osm_zones(fetch.osm(t), j)
        rows.append(pd.concat([traffic, st, sig, osm], axis=1).fillna(0).assign(year=t))
        print(t, "OSM:", osm.sum().round().astype(int).to_dict())
    out = pd.concat(rows).rename_axis(["zx", "zy"]).reset_index()
    out.to_csv(DATA / "processed" / "zone_context.csv", index=False)
    print(f"{len(p):,} traffic points, {len(j):,} junctions -> {len(out):,} zone-years in zone_context.csv")
    print(f"zones with a traffic point: {(traffic.traffic_points > 0).sum():,}; junctions without install date: {(j.installed == 1900).sum()}")

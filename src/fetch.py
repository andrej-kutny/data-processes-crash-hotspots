"""Every raw file the pipeline needs, downloaded only if missing, into data/raw/<source>/. First step of run_all.sh.

    python src/fetch.py                  # everything for the period below
    python src/fetch.py --refresh-weather

The period is set here, once: crash files CRASH_YEARS, context (OpenStreetMap, sensors) for feature years YEARS,
traffic sensors for SENSOR_MONTHS of each of those years. Nothing outside it is downloaded (~1 GB in all).

Every file is recorded in data/raw/MANIFEST.csv (url, bytes, sha256, date). The manifest is in git, so anyone who
downloads a file again can see whether the source has changed since our run: a WARNING is printed if the hash differs.
Sources resolved through the datos.madrid.es catalogue API (the file URLs change when the city republishes them).
"""
import csv
import datetime
import functools
import hashlib
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
MANIFEST = RAW / "MANIFEST.csv"
CRASH_YEARS = range(2019, 2027)  # 2019-2020 only feed the 3-year windows of feature year 2021
YEARS = range(2021, 2027)  # feature years 2021-2025, and 2026 for the live list (score.py)
SENSOR_MONTHS = (10,)  # October: see FINDINGS.md for why one month is enough
MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
CKAN = "https://datos.madrid.es/api/3/action/package_show?id="
FIELDS = ["path", "url", "bytes", "sha256", "recorded"]
WEATHER = RAW / "weather" / f"hourly_{CRASH_YEARS[0]}-{CRASH_YEARS[-1]}.csv"
WEATHER_VARS = "temperature_2m,relative_humidity_2m,precipitation,rain,snowfall,weather_code,cloud_cover,wind_speed_10m,is_day"


def _sha(f):
    """sha256 of the content; for text files carriage returns are ignored (git and editors change line endings)."""
    text = f.suffix in (".csv", ".kml")
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b.replace(b"\r", b"") if text else b)
    return h.hexdigest()


def _manifest():
    return {r["path"]: r for r in csv.DictReader(open(MANIFEST))} if MANIFEST.exists() else {}


def _log(rel, url, f):
    m, sha = _manifest(), _sha(f)
    if rel in m and m[rel]["sha256"] != sha:
        print(f"   WARNING {rel}: differs from the file in our run (sha256 {m[rel]['sha256'][:12]}...): the source was revised")
    m[rel] = {"path": rel, "url": url, "bytes": f.stat().st_size, "sha256": sha, "recorded": datetime.date.today().isoformat()}
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(m[k] for k in sorted(m))


def get(rel, url):
    """data/raw/<rel>, downloaded from url() if missing. url is a function, so the catalogue is only asked when needed."""
    f = RAW / rel
    if f.exists():
        if rel not in _manifest():
            _log(rel, url(), f)  # downloaded before the manifest existed
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    u = url()
    print(f"   downloading {rel}", flush=True)
    tmp = f.with_name(f.name + ".part")
    with urllib.request.urlopen(u, timeout=600) as r, open(tmp, "wb") as out:
        shutil.copyfileobj(r, out)
    tmp.rename(f)
    _log(rel, u, f)
    return f


@functools.lru_cache
def _resources(dataset):
    return json.load(urllib.request.urlopen(CKAN + dataset, timeout=120))["result"]["resources"]


def ckan(dataset, words, fmt):
    """URL of the one resource of a datos.madrid.es dataset whose description contains all `words`, in format `fmt`."""
    hits = [r["url"] for r in _resources(dataset) if r.get("format") == fmt
            and all(w in (r.get("description") or r["name"]).lower() for w in words)]
    if len(hits) != 1:
        sys.exit(f"{dataset}: {len(hits)} {fmt} resources match {words}; check the catalogue and fix fetch.py")
    return hits[0]


def crashes():
    get("crashes/300228-29-accidentes-trafico-detalle.pdf", lambda: "https://datos.madrid.es/dataset/300228-0-accidentes-"
        "trafico-detalle/resource/300228-29-accidentes-trafico-detalle/download/estructura_conjuntodatos_accidentesv2.pdf")
    return [get(f"crashes/{y}.csv", lambda y=y: ckan("300228-0-accidentes-trafico-detalle", [f"accidentes de tráfico {y}"], "CSV"))
            for y in CRASH_YEARS]


def imd():
    return get("traffic/imd_2019.kml", lambda: "https://datos.madrid.es/dataset/203962-0-trafico-imd/resource/"
               "203962-17-trafico-imd-kml/download/203962-17-trafico-imd-kml")


def junctions():
    return get("junctions/cruces_2026-11.csv", lambda: "https://datos.madrid.es/dataset/300275-0-cruces-semaforizados/"
               "resource/300275-0-cruces-semaforizados-csv/download/cruces_11-2026.csv")


def osm(t):
    """OpenStreetMap as on 31 Dec of feature year t: Geofabrik's snapshot of 1 Jan t+1 (2026, the live year: 1 Jan 2026)."""
    name = f"madrid-{min(t + 1, 2026) % 100:02d}0101.osm.pbf"
    return get(f"osm/{name}", lambda: f"https://download.geofabrik.de/europe/spain/madrid/{name}")


def sensors(t, month):
    """15-minute counts of every traffic sensor in one month, and where each sensor was that month."""
    words = [MONTHS[month - 1], str(t)]
    counts = get(f"traffic/sensors/{month:02d}-{t}.zip", lambda: ckan("208627-0-transporte-ptomedida-historico", words, "ZIP"))
    where = get(f"traffic/sensors/location_{month:02d}-{t}.csv", lambda: ckan("202468-0-intensidad-trafico", words, "CSV"))
    return counts, where


def weather(refresh=False):
    """Hourly weather at one grid point (Open-Meteo archive, ERA5), from the first crash year to the last crash date."""
    last = pd.read_csv(crashes()[-1], sep=";", encoding="utf-8-sig", usecols=["fecha"]).fecha
    end = pd.to_datetime(last, format="%d/%m/%Y").max().date()
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=40.4168&longitude=-3.7038&timezone=Europe/Madrid"
           f"&start_date={CRASH_YEARS[0]}-01-01&end_date={end}&format=csv&hourly={WEATHER_VARS}")
    if WEATHER.exists() and not refresh:
        return get(WEATHER.relative_to(RAW).as_posix(), lambda: url)
    w = pd.read_csv(io.StringIO(urllib.request.urlopen(url, timeout=300).read().decode()), skiprows=3)  # 3 metadata lines
    w.columns = ["time"] + WEATHER_VARS.split(",")
    WEATHER.parent.mkdir(parents=True, exist_ok=True)
    w.to_csv(WEATHER, index=False)
    _log(WEATHER.relative_to(RAW).as_posix(), url, WEATHER)
    return WEATHER


if __name__ == "__main__":
    files = crashes() + [weather("--refresh-weather" in sys.argv), imd(), junctions()]
    files += [osm(t) for t in YEARS] + [f for t in YEARS for m in SENSOR_MONTHS for f in sensors(t, m)]
    print(f"{len(files)} raw files present, {sum(f.stat().st_size for f in files) / 1e9:.2f} GB; manifest: data/raw/MANIFEST.csv")

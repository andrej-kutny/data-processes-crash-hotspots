"""Every raw file the pipeline needs, downloaded only if missing, into data/raw/<source>/. First step of run_all.sh.

    python src/fetch.py                # missing files + newer versions of the files we have (e.g. this year's crashes)
    python src/fetch.py --no-update    # missing files only: keeps exactly the versions recorded in MANIFEST.csv

The period is set here, once: crash files CRASH_YEARS, context (OpenStreetMap, sensors) for feature years YEARS,
traffic sensors for SENSOR_MONTHS of each of those years. Nothing outside it is downloaded (~1 GB in all).

Every file is recorded in data/raw/MANIFEST.csv (url, catalogue version, bytes, sha256, date). The manifest is in git,
so any update shows up as a diff, and the previous version of a file stays in git history. Nothing is deleted: a newer
version replaces the file of the same year; files of other years stay.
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
FIELDS = ["path", "url", "version", "bytes", "sha256", "recorded"]
UPDATE = False  # True when fetch.py runs as the first step: also look for newer versions of the files we have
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


def _log(rel, url, version, f):
    m, sha = _manifest(), _sha(f)
    if rel in m and m[rel]["sha256"] != sha:
        print(f"   {rel}: content differs from the version recorded on {m[rel]['recorded']} (sha256 {m[rel]['sha256'][:12]}...)")
    m[rel] = {"path": rel, "url": url, "version": version, "bytes": f.stat().st_size, "sha256": sha,
              "recorded": datetime.date.today().isoformat()}
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(m[k] for k in sorted(m))


def get(rel, source):
    """data/raw/<rel>. source() -> (url, version) is only called when needed. Downloaded if missing; when UPDATE is on,
    also replaced if the catalogue lists a newer version than the one in the manifest. No file is ever deleted."""
    f, m = RAW / rel, _manifest().get(rel)
    if f.exists() and m and m.get("version") and not UPDATE:
        return f
    try:
        url, version = source()
    except OSError as e:  # offline: carry on with the local file
        if f.exists():
            print(f"   {rel}: catalogue not reachable ({e}); using the local file")
            return f
        raise
    if f.exists():
        if not (m and m.get("version")):  # first time we record this file: it is the catalogue's current version
            _log(rel, url, version, f)
            return f
        if (url, version) == (m["url"], m["version"]):
            return f
        print(f"   {rel}: newer version in the catalogue ({m['version']} -> {version})", flush=True)
    else:
        print(f"   downloading {rel}", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as out:
        shutil.copyfileobj(r, out)
    tmp.replace(f)
    _log(rel, url, version, f)
    return f


def fixed(url):
    """Source of a file that is never republished (a dated snapshot): same URL, same version."""
    return lambda: (url, "fixed")


@functools.lru_cache
def _resources(dataset):
    return json.load(urllib.request.urlopen(CKAN + dataset, timeout=120))["result"]["resources"]


def ckan(dataset, words, fmt):
    """(url, version) of the one resource of a datos.madrid.es dataset whose description contains all `words`, in
    format `fmt`. Version = size and last-modified date in the catalogue: it changes when the city republishes the file."""
    hits = [(r["url"], f"{r.get('size')} {r.get('last_modified')}") for r in _resources(dataset) if r.get("format") == fmt
            and all(w in (r.get("description") or r["name"]).lower() for w in words)]
    if len(hits) != 1:
        sys.exit(f"{dataset}: {len(hits)} {fmt} resources match {words}; check the catalogue and fix fetch.py")
    return hits[0]


def crashes():
    get("crashes/300228-29-accidentes-trafico-detalle.pdf", fixed("https://datos.madrid.es/dataset/300228-0-accidentes-"
        "trafico-detalle/resource/300228-29-accidentes-trafico-detalle/download/estructura_conjuntodatos_accidentesv2.pdf"))
    return [get(f"crashes/{y}.csv", lambda y=y: ckan("300228-0-accidentes-trafico-detalle", [f"accidentes de tráfico {y}"], "CSV"))
            for y in CRASH_YEARS]


def imd():
    return get("traffic/imd_2019.kml", fixed("https://datos.madrid.es/dataset/203962-0-trafico-imd/resource/"
                                             "203962-17-trafico-imd-kml/download/203962-17-trafico-imd-kml"))


def junctions():
    return get("junctions/cruces_2026-11.csv", fixed("https://datos.madrid.es/dataset/300275-0-cruces-semaforizados/"
                                                     "resource/300275-0-cruces-semaforizados-csv/download/cruces_11-2026.csv"))


def osm(t):
    """OpenStreetMap as on 31 Dec of feature year t: Geofabrik's snapshot of 1 Jan t+1 (2026, the live year: 1 Jan 2026)."""
    name = f"madrid-{min(t + 1, 2026) % 100:02d}0101.osm.pbf"
    return get(f"osm/{name}", fixed(f"https://download.geofabrik.de/europe/spain/madrid/{name}"))


def sensors(t, month):
    """15-minute counts of every traffic sensor in one month, and where each sensor was that month."""
    words = [MONTHS[month - 1], str(t)]
    counts = get(f"traffic/sensors/{month:02d}-{t}.zip", lambda: ckan("208627-0-transporte-ptomedida-historico", words, "ZIP"))
    where = get(f"traffic/sensors/location_{month:02d}-{t}.csv", lambda: ckan("202468-0-intensidad-trafico", words, "CSV"))
    return counts, where


def _crash_end():
    last = pd.read_csv(crashes()[-1], sep=";", encoding="utf-8-sig", usecols=["fecha"]).fecha
    return pd.to_datetime(last, format="%d/%m/%Y").max().date()


def visibility():
    """Visibility (miles, capped at 6.21 = 10 km) from the METAR reports of Madrid-Barajas airport (LEMD), every 30 min,
    via the Iowa Environmental Mesonet archive. The only hourly visibility record for Madrid; ERA5 has none."""
    end = _crash_end()
    url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=LEMD&data=vsby"
           f"&year1={CRASH_YEARS[0]}&month1=1&day1=1&year2={end.year}&month2={end.month}&day2={end.day}"
           "&tz=Europe%2FMadrid&format=onlycomma&latlon=no&missing=M&trace=T&report_type=3&report_type=4")
    return get(f"weather/visibility_LEMD_{CRASH_YEARS[0]}-{CRASH_YEARS[-1]}.csv", lambda: (url, f"to {end}"))


def weather():
    """Hourly weather at one grid point (Open-Meteo archive, ERA5), from the first crash year to the last crash date.
    With UPDATE on, downloaded again when the crash files reach further than the weather file."""
    end = _crash_end()
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=40.4168&longitude=-3.7038&timezone=Europe/Madrid"
           f"&start_date={CRASH_YEARS[0]}-01-01&end_date={end}&format=csv&hourly={WEATHER_VARS}")
    rel, m = WEATHER.relative_to(RAW).as_posix(), _manifest().get(WEATHER.relative_to(RAW).as_posix())
    if WEATHER.exists() and (not UPDATE or (m and m["url"] == url)):
        if not (m and m.get("version")):
            _log(rel, url, f"to {end}", WEATHER)
        return WEATHER
    print(f"   downloading {rel} (to {end})", flush=True)
    w = pd.read_csv(io.StringIO(urllib.request.urlopen(url, timeout=300).read().decode()), skiprows=3)  # 3 metadata lines
    w.columns = ["time"] + WEATHER_VARS.split(",")
    WEATHER.parent.mkdir(parents=True, exist_ok=True)
    w.to_csv(WEATHER, index=False)
    _log(rel, url, f"to {end}", WEATHER)
    return WEATHER


if __name__ == "__main__":
    if set(sys.argv[1:]) - {"--no-update"}:
        sys.exit(__doc__)  # unknown flag (e.g. --help): show usage instead of running
    UPDATE = "--no-update" not in sys.argv
    files = crashes() + [weather(), visibility(), imd(), junctions()]
    files += [osm(t) for t in YEARS] + [f for t in YEARS for m in SENSOR_MONTHS for f in sensors(t, m)]
    print(f"{len(files)} raw files present, {sum(f.stat().st_size for f in files) / 1e9:.2f} GB; manifest: data/raw/MANIFEST.csv")

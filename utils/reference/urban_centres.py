"""City size: the urban centre of the Global Human Settlement Layer (GHS-UCDB R2024A V1-2) in which a locality lies.

Rule: the urban centre whose polygon contains the locality's coordinates, else the nearest centre within NEAREST_KM,
else none. Population: GH_POP_TOT_2020. The polygons are in Mollweide (ESRI:54009, sphere of radius RADIUS); points
are projected forward, distances are great-circle kilometres to the nearest point of the polygon.
"""
import hashlib
import math
import os
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

NEAREST_KM = 10.0
RADIUS = 6378137.0
LAYER = "GHSL_UCDB_THEME_GHSL_GLOBE_R2024A"
URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_UCDB_GLOBE_R2024A/GHS_UCDB_GLOBE_R2024A/V1-2/"
       "GHS_UCDB_GLOBE_R2024A_V1_2.zip")
SIZE = 276662440


def download(folder):
    """Fetch and unpack the database (277 MB); returns the path of the GeoPackage."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "GHS_UCDB_GLOBE_R2024A_V1_2.zip"
    if not (archive.exists() and archive.stat().st_size == SIZE):
        part = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        os.replace(part, archive)
    if archive.stat().st_size != SIZE:
        raise ValueError(f"{archive} has {archive.stat().st_size} bytes, expected {SIZE}")
    with zipfile.ZipFile(archive) as f:
        f.extractall(folder / "unz")
    print("sha256", hashlib.sha256(archive.read_bytes()).hexdigest())
    return folder / "unz" / "GHS_UCDB_GLOBE_R2024A.gpkg"


def _project(lat, lon):
    phi, lam = math.radians(lat), math.radians(lon)
    t = phi
    for _ in range(50):
        f = 2 * t + math.sin(2 * t) - math.pi * math.sin(phi)
        d = 2 + 2 * math.cos(2 * t)
        if abs(d) < 1e-12:
            break
        t -= f / d
    return 2 * math.sqrt(2) / math.pi * RADIUS * lam * math.cos(t), math.sqrt(2) * RADIUS * math.sin(t)


def _unproject(x, y):
    t = math.asin(max(-1, min(1, y / (math.sqrt(2) * RADIUS))))
    phi = math.asin(max(-1, min(1, (2 * t + math.sin(2 * t)) / math.pi)))
    lam = math.pi * x / (2 * math.sqrt(2) * RADIUS * math.cos(t)) if abs(math.cos(t)) > 1e-12 else 0.0
    return math.degrees(phi), math.degrees(lam)


def _great_circle_km(a, b, c, d):
    p1, p2, dl = math.radians(a), math.radians(c), math.radians(d - b)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def _geometry(blob, wkb):
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
    return wkb.loads(bytes(blob[8 + envelope:]))


def match(mapping, geopackage):
    """The urban centre of every locality of the mapping (a table with id, locality, country, lat, lon)."""
    from shapely import Point, STRtree, wkb
    from shapely.ops import nearest_points

    rows = sqlite3.connect(geopackage).execute(
        f'select ID_UC_G0, GC_UCN_MAI_2025, GC_CNT_GAD_2025, GC_UCA_KM2_2025, GH_POP_TOT_2020, geom from "{LAYER}"'
    ).fetchall()
    polygons = [_geometry(r[5], wkb) for r in rows]
    tree = STRtree(polygons)
    out = []
    for m in mapping.itertuples():
        lat, lon = float(m.lat), float(m.lon)
        point = Point(*_project(lat, lon))
        hit = [int(i) for i in tree.query(point, predicate="intersects")]
        kind, k, distance = "unmatched", None, None
        if hit:
            k = min(hit, key=lambda i: polygons[i].area)
            kind, distance = "contains", 0.0
        else:
            best = None
            for i in tree.query(point.buffer(25000)):      # projected metres; the test in kilometres decides
                q = nearest_points(polygons[int(i)], point)[0]
                km = _great_circle_km(lat, lon, *_unproject(q.x, q.y))
                if best is None or km < best[1]:
                    best = (int(i), km)
            if best:
                distance = best[1]
                if distance <= NEAREST_KM:
                    k, kind = best[0], f"nearest_within_{NEAREST_KM:.0f}km"
        r = rows[k] if k is not None else [None] * 5
        out.append({"id": m.id, "locality": m.locality, "country": m.country, "lat": lat, "lon": lon, "match": kind,
                    "ucdb_id": r[0], "ucdb_name": r[1], "ucdb_country": r[2], "ucdb_area_km2": r[3], "ucdb_pop": r[4],
                    "distance_km": None if distance is None else round(distance, 3), "n_containing": len(hit)})
    return pd.DataFrame(out)

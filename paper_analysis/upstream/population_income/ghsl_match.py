"""GHS-UCDB R2024A V1-2 -> localities of the mapping. Rule (fixed before the download): the urban centre
whose polygon contains the locality's coordinates; else the nearest centre within 10 km; else unmatched. Population:
GH_POP_TOT_2020 (epoch nearest 2020; GHSL theme layer). Polygons are in Mollweide (ESRI:54009, sphere R = 6378137);
points are projected forward, distances are great-circle km from the point to the nearest polygon point (inverse
projected). Run ghsl_fetch.py first.
Writes localities/ghsl_match.csv."""
import sys
from pathlib import Path
import csv
import math
import sqlite3
from collections import Counter
from shapely import wkb, STRtree, Point
from shapely.ops import nearest_points

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, RUN, remade  # noqa: E402
D = RUN / "ghsl"
R = 6378137.0
LAY = "GHSL_UCDB_THEME_GHSL_GLOBE_R2024A"


def fwd(lat, lon):
    phi, lam = math.radians(lat), math.radians(lon)
    t = phi
    for _ in range(50):
        f = 2 * t + math.sin(2 * t) - math.pi * math.sin(phi)
        d = 2 + 2 * math.cos(2 * t)
        if abs(d) < 1e-12:
            break
        t -= f / d
    return 2 * math.sqrt(2) / math.pi * R * lam * math.cos(t), math.sqrt(2) * R * math.sin(t)


def inv(x, y):
    t = math.asin(max(-1, min(1, y / (math.sqrt(2) * R))))
    phi = math.asin(max(-1, min(1, (2 * t + math.sin(2 * t)) / math.pi)))
    lam = math.pi * x / (2 * math.sqrt(2) * R * math.cos(t)) if abs(math.cos(t)) > 1e-12 else 0.0
    return math.degrees(phi), math.degrees(lam)


def hav(a, b, c, d):
    p1, p2, dl = math.radians(a), math.radians(c), math.radians(d - b)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def geom(blob):
    flags = blob[3]
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
    return wkb.loads(bytes(blob[8 + env:]))


c = sqlite3.connect(f"{D}/unz/GHS_UCDB_GLOBE_R2024A.gpkg")
rows = c.execute(f'select ID_UC_G0, GC_UCN_MAI_2025, GC_CNT_GAD_2025, GC_UCA_KM2_2025, GH_POP_TOT_2020, '
                 f'geom from "{LAY}"').fetchall()
ids = [r[0] for r in rows]
polys = [geom(r[5]) for r in rows]
tree = STRtree(polys)
out = []
mp = list(csv.DictReader(open(INPUTS / "localities/mapping.csv")))
for m in mp:
    lat, lon = float(m["lat"]), float(m["lon"])
    p = Point(*fwd(lat, lon))
    hit = [i for i in tree.query(p, predicate="intersects")]
    kind, k, dist = "unmatched", None, None
    if hit:
        k = int(hit[0]) if len(hit) == 1 else int(min(hit, key=lambda i: polys[i].area))
        kind, dist = "contains", 0.0
    else:
        cand = tree.query(p.buffer(25000))  # Mollweide metres; generous, the km test below decides
        best = None
        for i in cand:
            q = nearest_points(polys[int(i)], p)[0]
            dk = hav(lat, lon, *inv(q.x, q.y))
            if best is None or dk < best[1]:
                best = (int(i), dk)
        if best and best[1] <= 10.0:
            k, dist, kind = best[0], best[1], "nearest_within_10km"
        elif best:
            dist = best[1]
    r = rows[k] if k is not None else None
    out.append({"id": m["id"], "locality": m["locality"], "country": m["country"], "lat": lat, "lon": lon,
                "match": kind, "ucdb_id": r[0] if r else "", "ucdb_name": r[1] if r else "", "ucdb_country": r[2] if r
                else "", "ucdb_area_km2": r[3] if r else "", "ucdb_pop": r[4] if r else "", "distance_km": round(dist,
                                                                                                                 3)
                if dist is not None else "", "n_containing": len(hit)})
with open(remade("localities/ghsl_match.csv"), "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("localities", len(out), Counter(o["match"] for o in out), "multi-containing",
      sum(o["n_containing"] > 1 for o in out))

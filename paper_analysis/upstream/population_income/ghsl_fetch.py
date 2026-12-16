"""Download the GHS Urban Centre Database (GHS-UCDB R2024A V1-2, 277 MB) to RUN/ghsl, check its size, unzip it and list
the layers of the GeoPackage."""
import sys
from pathlib import Path
import hashlib
import json
import os
import sqlite3
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN  # noqa: E402
D = RUN / "ghsl"
URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_UCDB_GLOBE_R2024A/GHS_UCDB_GLOBE_R2024A/V1-2/"
       "GHS_UCDB_GLOBE_R2024A_V1_2.zip")
SIZE = 276662440
z = f"{D}/GHS_UCDB_GLOBE_R2024A_V1_2.zip"
os.makedirs(D, exist_ok=True)
if not (os.path.exists(z) and os.path.getsize(z) == SIZE):
    urllib.request.urlretrieve(URL, z + ".part")
    os.replace(z + ".part", z)
assert os.path.getsize(z) == SIZE, os.path.getsize(z)
h = hashlib.sha256(open(z, "rb").read()).hexdigest()
with zipfile.ZipFile(z) as f:
    names = f.namelist()
    f.extractall(f"{D}/unz")
inv = {"sha256": h, "size": SIZE, "files": names, "gpkg": {}}
for n in names:
    if n.lower().endswith(".gpkg"):
        c = sqlite3.connect(f"{D}/unz/{n}")
        for (t,) in c.execute("select table_name from gpkg_contents"):
            cols = [r[1] for r in c.execute(f'pragma table_info("{t}")')]
            nrow = c.execute(f'select count(*) from "{t}"').fetchone()[0]
            inv["gpkg"][f"{n}|{t}"] = {"rows": nrow, "cols": cols}
        inv["geom_cols"] = list(c.execute("select table_name, column_name, srs_id from gpkg_geometry_columns"))
json.dump(inv, open(f"{D}/inventory.json", "w"), indent=1)
print("sha256", h)

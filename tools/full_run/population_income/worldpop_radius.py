"""Population around each locality's point from one gridded source: WorldPop 2020, unconstrained global mosaic, 1 km
(30 arc-seconds), people per cell (WorldPop, www.worldpop.org, School of Geography and Environmental Science,
University of Southampton; Department of Geography and Geosciences, University of Louisville; Departement de
Geographie, Universite de Namur; and Center for International Earth Science Information Network (CIESIN), Columbia
University (2018). Global High Resolution Population Denominators Project, funded by The Bill and Melinda Gates
Foundation (OPP1134076). https://dx.doi.org/10.5258/SOTON/WP00647. Licence CC BY 4.0).

File: https://data.worldpop.org/GIS/Population/Global_2000_2020/2020/0_Mosaicked/ppp_2020_1km_Aggregated.tif
(869,715,253 bytes, sha256 d98f9efd911ed4afed696dff9024b20a4e3ec5bf6c0e21f241a26725b7df0866, downloaded 2026-12-24).

For every locality of the mapping (lat, lon): the sum of the cells whose centre lies within 2, 5 and 10 km
(great-circle distance) of the point. Writes localities/worldpop_radius.csv.gz: id, worldpop_2km, worldpop_5km,
worldpop_10km (people, rounded to whole numbers).

Needs rasterio (not a dependency of the analysis):
    uv run --with rasterio python tools/full_run/population_income/worldpop_radius.py RASTER MAPPING OUT
"""
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

RADII_KM = (2, 5, 10)
EARTH_KM = 6371.0088


def sums(src, lat, lon):
    """Population within each radius of (lat, lon)."""
    r_deg = max(RADII_KM) / 111.0 + 0.02
    dlon = r_deg / max(np.cos(np.radians(lat)), 0.05)
    row0, col0 = src.index(lon - dlon, lat + r_deg)
    row1, col1 = src.index(lon + dlon, lat - r_deg)
    row0, col0 = max(row0, 0), max(col0, 0)
    row1, col1 = min(row1 + 1, src.height), min(col1 + 1, src.width)
    win = Window(col0, row0, col1 - col0, row1 - row0)
    v = src.read(1, window=win, masked=True).filled(0).astype(float)
    v[v < 0] = 0
    rows, cols = np.mgrid[row0:row1, col0:col1]
    xs, ys = rasterio.transform.xy(src.transform, rows.ravel(), cols.ravel())
    lam, phi = np.radians(np.asarray(xs)), np.radians(np.asarray(ys))
    a = np.sin((phi - np.radians(lat)) / 2) ** 2 + np.cos(phi) * np.cos(np.radians(lat)) * np.sin(
        (lam - np.radians(lon)) / 2) ** 2
    d = 2 * EARTH_KM * np.arcsin(np.sqrt(a))
    flat = v.ravel()
    return [float(flat[d <= r].sum()) for r in RADII_KM]


def main():
    raster, mapping, out = sys.argv[1:4]
    m = pd.read_csv(mapping, usecols=["id", "lat", "lon"]).dropna()
    rows = []
    with rasterio.open(raster) as src:
        for r in m.itertuples():
            rows.append([int(r.id), *sums(src, float(r.lat), float(r.lon))])
    t = pd.DataFrame(rows, columns=["id", *[f"worldpop_{k}km" for k in RADII_KM]])
    t.iloc[:, 1:] = t.iloc[:, 1:].round(0)
    t.astype({c: "int64" for c in t.columns}).to_csv(out, index=False)
    print(len(t), "localities written to", out)


if __name__ == "__main__":
    main()

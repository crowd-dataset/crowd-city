"""Degree of urbanisation at each locality: the class of the GHS-SMOD grid (R2023A, epoch 2020, 1 km, Mollweide;
European Commission, JRC) at the locality's coordinates in the mapping, and its group: rural (classes 11 to 13), towns
and suburbs (21 to 23) or urban centre (30); 10 is water.

    python smod_classes.py --grid GRID.tif --mapping MAPPING --out FILE

Needs rasterio and pyproj (a small environment of its own; not a dependency of the analysis).
"""
import argparse

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

GROUPS = {11: "rural", 12: "rural", 13: "rural", 21: "towns_suburbs", 22: "towns_suburbs", 23: "towns_suburbs",
          30: "urban_centre", 10: "water"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    m = pd.read_csv(args.mapping, usecols=["id", "lat", "lon"])
    with rasterio.open(args.grid) as grid:
        to_grid = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
        x, y = to_grid.transform(m.lon.to_numpy(float), m.lat.to_numpy(float))
        values = np.array([v[0] for v in grid.sample(zip(x, y))])
        nodata = grid.nodata
    m["smod_class"] = values.astype(int)
    if nodata is not None:
        m.loc[m.smod_class == int(nodata), "smod_class"] = -1
    m["smod_group"] = m.smod_class.map(GROUPS).fillna("none")
    m[["id", "smod_class", "smod_group"]].to_csv(args.out, index=False)
    print(m.smod_group.value_counts().to_dict())


if __name__ == "__main__":
    main()

"""Functional urban area of each locality: the GHS-FUA R2019A polygon (European Commission, JRC; Schiavina et al. 2019,
https://data.jrc.ec.europa.eu/dataset/347f0337-f2da-4592-87b3-e25975ec2c95) that contains the locality's point
(mapping lat / lon); no nearest-polygon rule. Writes localities/fua_match.csv.gz: id, fua_id, fua_name, fua_iso3,
fua_pop (2015 population of the FUA), fua_area_km2; localities outside every FUA have empty fields.

Needs geopandas (not a dependency of the analysis): uv run --with geopandas python fua_match.py FUA_FILE MAPPING OUT
FUA_FILE: the GeoPackage or shapefile of GHS_FUA_UCDB2015_GLOBE_R2019A_54009_1K_V1_0 (World Mollweide)."""
import sys

import geopandas as gpd
import pandas as pd


def column(frame, *names):
    lower = {c.lower(): c for c in frame.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    raise KeyError(f"none of {names} in {list(frame.columns)}")


def main():
    fua_file, mapping_file, out = sys.argv[1:4]
    fua = gpd.read_file(fua_file)
    cols = {"fua_id": column(fua, "eFUA_ID"), "fua_name": column(fua, "eFUA_name"),
            "fua_iso3": column(fua, "Cntry_ISO"), "fua_pop": column(fua, "FUA_p_2015"),
            "fua_area_km2": column(fua, "FUA_area")}
    fua = fua[[*cols.values(), "geometry"]].rename(columns={v: k for k, v in cols.items()})
    m = pd.read_csv(mapping_file, usecols=["id", "lat", "lon"])
    points = gpd.GeoDataFrame(m[["id"]], geometry=gpd.points_from_xy(m.lon, m.lat), crs="EPSG:4326").to_crs(fua.crs)
    joined = gpd.sjoin(points, fua, how="left", predicate="within")
    if joined.id.duplicated().any():
        raise SystemExit(f"{int(joined.id.duplicated().sum())} localities fall in more than one FUA")
    table = pd.DataFrame(joined[["id", *cols]]).sort_values("id")
    table.to_csv(out, index=False)
    print("localities", len(table), "inside an FUA", int(table.fua_id.notna().sum()))


if __name__ == "__main__":
    main()

"""Near-surface air temperature of each locality: NASA POWER climatology (parameter T2M, air temperature at 2 m from
MERRA-2, monthly and annual means over January 2001 - December 2025), one point query per locality at the mapping's
coordinates (https://power.larc.nasa.gov/api/temporal/climatology/point). Writes
reference_data/locality_temperature.csv (id, lat, lon, t_ann, t_01 ... t_12 in degrees C), which the
city-size analysis reads.

Usage: python locality_temperature.py FOLDER
FOLDER keeps one JSON response per locality (<id>.json); responses already there are not fetched again.
Data: NASA Langley Research Center POWER Project, funded through the NASA Earth Science Applied Science Program."""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
STORED = REPO / "results" / "full_run"
URL = ("https://power.larc.nasa.gov/api/temporal/climatology/point?parameters=T2M&community=RE"
       "&longitude={lon:.4f}&latitude={lat:.4f}&format=JSON")
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def fetch(row, folder):
    """One locality, at most one request a second; the service answers 429 when asked too often: wait and retry."""
    path = folder / f"{int(row.id)}.json"
    for attempt in range(8):
        if path.exists():
            return True
        try:
            request = urllib.request.Request(URL.format(lon=row.lon, lat=row.lat),
                                             headers={"User-Agent": "research-analysis-client"})
            data = urllib.request.urlopen(request, timeout=90).read()
            json.loads(data)
            path.write_bytes(data)
            time.sleep(1)
        except (OSError, ValueError):
            time.sleep(60 * (attempt + 1))
    return path.exists()


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ids = [int(k) for k in json.loads((STORED / "footage" / "analysed_localities.json").read_text())["places"]]
    mapping = pd.read_csv(STORED / "localities" / "mapping.csv.gz", usecols=["id", "lat", "lon"])
    mapping = mapping[mapping.id.isin(ids)]
    done = [fetch(r, folder) for r in mapping.itertuples()]
    if not all(done):
        sys.exit(f"{done.count(False)} localities without a response; run again")
    rows = []
    for r in mapping.itertuples():
        t = json.loads((folder / f"{int(r.id)}.json").read_text())["properties"]["parameter"]["T2M"]
        rows.append({"id": int(r.id), "lat": r.lat, "lon": r.lon, "t_ann": t["ANN"],
                     **{f"t_{i + 1:02d}": t[m] for i, m in enumerate(MONTHS)}})
    table = pd.DataFrame(rows).sort_values("id")
    assert (table.drop(columns=["id", "lat", "lon"]) > -100).all().all(), "fill values in the responses"
    table.to_csv(REPO / "reference_data" / "locality_temperature.csv", index=False)
    print(f"{len(table)} localities written")


if __name__ == "__main__":
    main(sys.argv[1])

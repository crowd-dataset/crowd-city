"""Table of the crossings with a reliable speed (the crossing-speed measure) from the table of all picks.

Writes reliable_crossings.csv.gz from picks.csv.gz (speeds at the exact frame rate) and
reliable_crossings_name_rate.csv.gz
from picks_name_rate.csv.gz (speeds at the whole-number rate in the file name). Each crossing gets its locality,
country,
channel and drive_hours: the footage of the drive it belongs to (one channel's uploads of one day)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402
from footage import drive_hours  # noqa: E402


def plist(s):
    s = str(s).strip()
    return [x.strip() for x in s.strip("[]").split(",") if x.strip()] if s.startswith("[") else []


MAP = INPUTS / "localities/mapping.csv"
mp = pd.read_csv(MAP)
DR = drive_hours(pl.read_csv(MAP, infer_schema_length=0))
key2id = {f"{r.locality}_{r.lat}_{r.lon}": r.id for r in mp.itertuples()}
iso3 = mp.set_index("id").iso3
vid_ch = {}
for r in mp.itertuples():
    for v, c in zip(plist(r.videos), plist(r.channel)):
        vid_ch.setdefault(v, c)
COLS = ["segment", "video", "track", "locality_id", "iso3", "channel", "night", "fps", "duration_s", "median_height",
        "persons_per_min", "motorcycles_per_min", "speed", "speed_22", "speed_uncertainty", "drive_hours"]
for tag in ("", "_name_rate"):
    D = pd.read_csv(INPUTS / f"crossings/picks{tag}.csv.gz", dtype={"track": str, "video": str})
    D["locality_id"] = D.city_key.map(key2id)
    D = D[D.locality_id.notna() & (D.valid == 1)].copy()
    D["locality_id"] = D.locality_id.astype(int)
    D["iso3"] = D.locality_id.map(iso3)
    D["channel"] = D.video.map(vid_ch).fillna(D.video)
    D["night"] = pd.to_numeric(D.night, errors="coerce")
    D["drive_hours"] = D.video.map(lambda v: DR.get(v, (None, np.nan))[1])
    D["speed"] = D.speed_P.astype(float)
    D[COLS].to_csv(remade(f"crossings/reliable_crossings{tag}.csv.gz"), index=False, float_format="%.6g")
    print(tag or "exact", len(D))

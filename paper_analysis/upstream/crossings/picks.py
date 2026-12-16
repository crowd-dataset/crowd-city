"""One row per crossing the road rule picked (the rows of the merged per-track table), with the whole-track speed
(speed_P, when speed_status == valid), the on-road speed (item 22 of the merged results) and covariates."""
import sys
from pathlib import Path
import csv
import gzip
import pickle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN, remade  # noqa: E402
R = RUN / "merged"
r = pickle.load(open(f"{R}/results.pickle", "rb"))
stemkey = {}
conflicts = 0
for item in (22, 12, 15, 23):
    for key, segs in (r[item] or {}).items():
        if not isinstance(segs, dict):
            continue
        for stem in segs:
            if stem in stemkey and stemkey[stem] != key:
                conflicts += 1
            stemkey.setdefault(stem, key)
it22 = {(s, str(t)): float(v) for k, segs in r[22].items() for s, tr in (segs or {}).items() for t,
        v in (tr or {}).items()}
n = nokey = n22 = 0
with gzip.open(remade("crossings/picks_name_rate.csv.gz"), "wt", newline="") as out, \
        open(f"{R}/crossing_speed/crowd_crossing_speed_tracks.csv", newline="") as h:
    w = csv.writer(out)
    w.writerow(["segment", "video", "track", "locality", "state", "country", "city_key", "night", "fps", "duration_s",
                "median_height", "persons_per_min", "motorcycles_per_min", "valid", "speed_P", "speed_22",
                "speed_uncertainty"])
    for row in csv.DictReader(h):
        stem = row["source_id"]
        tid = str(row["prediction_track_id"])
        key = stemkey.get(stem)
        city, night = key.rsplit("_", 1) if key else ("", "")
        nokey += key is None
        ppm = (r[12].get(key) or {}).get(stem) if key else None
        mpm = (r[15].get(key) or {}).get(stem) if key else None
        valid = row["speed_status"] == "valid"
        v22 = it22.get((stem, tid))
        n22 += v22 is not None
        w.writerow([stem, stem.rsplit("_", 2)[0], tid, row["locality"], row["state"], row["country"], city, night,
                    row["fps"], row["duration_seconds"], row["median_height"], ppm, mpm, int(valid),
                    row["estimated_crossing_speed_mps"] if valid else "", "" if v22 is None else round(v22, 6),
                    row["speed_uncertainty_mps"]])
        n += 1
print("PICKS", n, "no_city_key", nokey, "with_item22", n22, "of", len(it22), "stem_key_conflicts", conflicts)

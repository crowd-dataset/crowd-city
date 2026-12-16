"""Table of the crossings with their speed on the road, from the merged results.pickle: item 22 (city key -> stem ->
track -> speed; night from the key's suffix), persons per minute (item 12) and motorcycles per minute (item 15) per
city
key x stem, plus fields of the merged per-track table (fps, duration, median box height)."""
import sys
from pathlib import Path
import csv
import gzip
import pickle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN, remade  # noqa: E402
R = RUN / "merged"
r = pickle.load(open(f"{R}/results.pickle", "rb"))
tr = {}
with open(f"{R}/crossing_speed/crowd_crossing_speed_tracks.csv", newline="") as h:
    for row in csv.DictReader(h):
        tr[(row["source_id"], str(row["prediction_track_id"]))] = (row["fps"], row["duration_seconds"],
                                                                   row["median_height"], row["speed_uncertainty_mps"])
n = miss = 0
with gzip.open(remade("crossings/crossings_on_road.csv.gz"), "wt", newline="") as h:
    w = csv.writer(h)
    w.writerow(["city", "night", "segment", "track", "speed", "persons_per_min", "motorcycles_per_min", "fps",
                "duration_s", "median_height", "speed_uncertainty"])
    for key, segs in r[22].items():
        city, night = key.rsplit("_", 1)
        for stem, tracks in (segs or {}).items():
            ppm = (r[12].get(key) or {}).get(stem)
            mpm = (r[15].get(key) or {}).get(stem)
            for tid, v in (tracks or {}).items():
                if v is None or v != v:
                    continue
                t = tr.get((stem, str(tid)))
                miss += t is None
                w.writerow([city, night, stem, tid, round(float(v), 5), ppm, mpm, *(t or ("", "", "", ""))])
                n += 1
print("CROSSINGS", n, "without track fields", miss)

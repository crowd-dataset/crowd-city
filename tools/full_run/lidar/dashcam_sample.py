"""Sample of the dashcam crossings for perturb_dashcam.py, fixed before any perturbation was computed: reliable
crossings after the drive limit
(inputs/crossings/reliable_crossings_name_rate.csv.gz, drive_hours <= 4.5), localities with >= 50 such crossings (the
speed
analysis' main threshold); per locality, its segments in random order (seed 20261216) until >= 70 tracks; all its
reliable crossings count. Drawn from the table at the rounded frame rate. Writes segment, locality_id, n_tracks."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
P = pd.read_csv(INPUTS / "crossings/reliable_crossings_name_rate.csv.gz", dtype={"track": str})
P = P[~(P.drive_hours > 4.5)]
n = P.groupby("locality_id").size()
P = P[P.locality_id.isin(n[n >= 50].index)]
rng = np.random.default_rng(20261216)
ch = []
for loc, g in P.groupby("locality_id", sort=True):
    segs = g.groupby("segment").size()
    k = 0
    for s in rng.permutation(segs.index.to_numpy()):
        ch.append((s, loc, int(segs[s])))
        k += segs[s]
        if k >= 70:
            break
S = pd.DataFrame(ch, columns=["segment", "locality_id", "n_tracks"])
assert S.segment.is_unique
S.to_csv(remade("lidar/dashcam_sample.csv.gz"), index=False)
print("localities", S.locality_id.nunique(), "segments", len(S), "tracks", S.n_tracks.sum(), "of", len(P))

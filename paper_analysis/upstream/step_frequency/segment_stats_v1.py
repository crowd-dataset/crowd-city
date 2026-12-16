"""Segment sums of the first pass (first_pass.py): one row per (stem, measure), measure = crossers | other (tracks of
>= 3 s that are not crossers). valid = validity of the first definition. lowcad = valid and cad <= 1.35 Hz: superset of
the tracks where the octave rule fired (the rule halves a peak in 2.6-2.7 Hz, giving 1.30-1.35 Hz)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN, remade  # noqa: E402
d = pd.read_parquet(RUN / "step_frequency/first_pass/all_tracks.parquet")
d["measure"] = np.where(d.crosser, "crossers", "other")
d["v"] = d.valid.astype(float)
d["c"] = np.where(d.valid == 1, d.cad_hz, 0.0)
d["c2"] = d.c ** 2
d["hv"] = np.where(d.valid == 1, d.med_h, 0.0)
d["hv2"] = d.hv ** 2
d["chv"] = d.c * d.hv
d["h"] = d.med_h
d["h2"] = d.med_h ** 2
d["h_v"] = d.med_h * d.v
low = (d.valid == 1) & (d.cad_hz <= 1.35)
d["nlow"] = low.astype(float)
d["c_nolow"] = np.where(low, 0.0, d.c)
d["c2_nolow"] = d.c_nolow ** 2
g = d.groupby(["stem", "measure"], sort=False)
out = g[["v", "c", "c2", "hv", "hv2", "chv", "h", "h2", "h_v", "nlow", "c_nolow", "c2_nolow"]].sum()
out["n_all"] = g.size()
out["loc"] = g["loc"].first()
out["rate_source"] = g["rate_source"].first()
out = out.reset_index().rename(columns={"v": "n_valid"})
out.to_csv(remade("step_frequency/segment_stats_v1.csv.gz"), index=False, float_format="%.6g")
print("SEGSTATS", len(out), int(out.n_all.sum()), int(out.n_valid.sum()))

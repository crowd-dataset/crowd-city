"""The chosen definition of step frequency (v2) and the strict variant applied to the features of track_features.py:
(1) segment sums per (stem, measure) in segment_stats_v1.py's format, for v2, strict and v1 recomputed (v1r: first
definition, riders kept); (2) per-track tables of the valid v2 and strict tracks (crossers and footpath).
v2: q >= 20.58, raw peak in [1.40, 2.60], octave rule of v1, p1/p2 >= 1, >= 3 s, median height >= 0.08, riders
(rider_share >= 0.2) excluded. Strict: q >= 20.58, raw peak in [1.45, 2.55], octave rule of v1, p1/p2 >= 1.5, >= 4 s,
height >= 0.10, riders excluded. Riders are left out of n_all too (they are not in v2's population)."""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN, remade  # noqa: E402

SRC = RUN / "step_frequency/track_features/all_tracks_v2features.parquet"
Q1 = 9.809912655253058
C = ["stem", "loc", "track", "rule_d", "selected", "dur_s", "rows", "med_h", "vx", "rider_share", "cad_v1", "q_v1",
     "octave", "p1", "p2", "peak_raw"]
d = pq.read_table(SRC, columns=C, filters=[("cls", "=", "person")]).to_pandas(strings_to_categorical=True)
d["crosser"] = (d.rule_d == 1) | (d.selected == 1)
d["measure"] = np.where(d.crosser, "crossers", "other")
raw = np.round(d.peak_raw.fillna(-9) * 100)
dom = np.where(d.p2.notna() & (d.p2 > 0), d.p1 / d.p2.where(d.p2 > 0, 1), np.inf)
fin = d.cad_v1.notna()
rider = d.rider_share.fillna(0) >= 0.2
d = d.drop(columns=["p1", "p2", "peak_raw", "octave", "rider_share"])
V = {"v1r": (fin & (d.q_v1 >= Q1) & (d.dur_s >= 3) & (d.med_h >= 0.08), pd.Series(True, index=d.index)),
     "v2": (fin & (d.q_v1 >= 20.58) & (raw >= 140) & (raw <= 260) & (dom >= 1.0) & (d.dur_s >= 3) & (d.med_h >= 0.08),
            ~rider), "strict": (fin & (d.q_v1 >= 20.58) & (raw >= 145) & (raw <= 255) & (dom >= 1.5) & (d.dur_s >= 4) &
                                (d.med_h >= 0.10), ~rider)}
summ = {}
for name, (val, keep) in V.items():
    e = d[keep].copy()
    v = val[keep]
    e["v"] = v.astype(float)
    e["c"] = np.where(v, e.cad_v1, 0.0)
    e["c2"] = e.c ** 2
    e["hv"] = np.where(v, e.med_h, 0.0)
    e["hv2"] = e.hv ** 2
    e["chv"] = e.c * e.hv
    e["h"] = e.med_h
    e["h2"] = e.med_h ** 2
    e["h_v"] = e.med_h * e.v
    low = v & (e.cad_v1 <= 1.35)
    e["nlow"] = low.astype(float)
    e["c_nolow"] = np.where(low, 0.0, e.c)
    e["c2_nolow"] = e.c_nolow ** 2
    g = e.groupby(["stem", "measure"], sort=False, observed=True)
    o = g[["v", "c", "c2", "hv", "hv2", "chv", "h", "h2", "h_v", "nlow", "c_nolow", "c2_nolow"]].sum()
    o["n_all"] = g.size()
    o["loc"] = g["loc"].first()
    o["rate_source"] = ""
    o = o.reset_index().rename(columns={"v": "n_valid"})
    o.to_csv(remade(f"step_frequency/segment_stats_{name}.csv.gz"), index=False, float_format="%.6g")
    summ[name] = {"tracks_in_population": int(len(e)), "valid": int(v.sum()),
                  "valid_crossers": int((v & e.crosser).sum()), "valid_footpath": int((v & ~e.crosser).sum())}
    del e
    if name != "v1r":
        t = d[keep & val][["stem", "loc", "track", "rule_d", "selected", "dur_s", "rows", "med_h", "cad_v1", "q_v1",
                           "vx", "crosser"]]
        t = t.rename(columns={"cad_v1": "cad_hz", "q_v1": "q", "vx": "x_slope"})
        t.to_csv(remade(f"step_frequency/tracks_{name}.csv.gz"), index=False, float_format="%.6g")
json.dump(summ, open(remade("step_frequency/tables_summary.json"), "w"), indent=1)
print(json.dumps(summ), flush=True)

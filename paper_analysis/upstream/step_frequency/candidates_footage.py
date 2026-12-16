"""Candidate definitions of step frequency, criteria 3 and 4 and the number of valid tracks, for every candidate, from
the features of track_features.py. No locality, country or population value is read: the columns read are listed in
COLS. Also completeness checks against first_pass.py's counts.

Candidate = (q threshold, band-edge margin m, octave option, peak dominance p1/p2, minimum duration, minimum median
box height); riders (rider_share >= 0.2) always excluded for persons. Valid: cad_v1 finite, q_v1 >= q,
raw peak (peak_raw) in [1.3 + m, 2.7 - m], octave option ("v1": rule as in v1; "invalid": tracks where it fired are
invalid), p1/p2 >= dominance (no second in-band peak counts as passing), dur_s >= duration, med_h >= height.
Reported cadence = cad_v1 (equal to the raw peak unless the v1 octave rule fired).
Edge pile-up (criteria 3b and 4): on the reported cadence in centi-Hz. Range [L, hi] with L = 1.3 + m, hi = 2.7 - m.
Low edge [L, L+0.10) plus any reported value below L (halved peaks under the v1 octave rule; conservative), high
edge (hi-0.10, hi], rest = between. Density per Hz = count / (grid points x 0.01). Pass: each edge density <=
rest density (point estimates, as written)."""
from pathlib import Path
import itertools
import json
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN, remade  # noqa: E402

SRC = RUN / "step_frequency/track_features/all_tracks_v2features.parquet"
Q1 = 9.809912655253058  # v1 Q (inputs/step_frequency/first_definition_check.json)
QS = [Q1, 14.28, 20.58]
MS = [0.0, 0.05, 0.10, 0.15]
OCT = ["v1", "invalid"]
DOMS = [1.0, 1.25, 1.5, 2.0]
DURS = [3.0, 4.0, 5.0]
HS = [0.08, 0.10, 0.15]
COLS = ["cls", "rule_d", "selected", "dur_s", "rows", "med_h", "rider_share", "rider_moto", "cad_v1", "q_v1",
        "octave", "f1", "p1", "p2", "peak_raw"]

pf = pq.ParquetFile(SRC)
cls = pf.read(columns=["cls"]).column("cls").to_pandas().astype("category").to_numpy()
A = {}
for c in COLS[1:]:  # one column at a time to save memory
    A[c] = pf.read(columns=[c]).column(c).to_numpy(zero_copy_only=False).astype(np.float64 if c in ("q_v1", "p1", "p2",
                                                                                                    "dur_s", "med_h")
                                                                                else np.float32)
n_all = len(cls)
per = cls == "person"
cross = per & ((A["rule_d"] == 1) | (A["selected"] == 1))
cad = A["cad_v1"]
fin = np.isfinite(cad)
code = np.where(fin, np.round(np.nan_to_num(cad) * 100), -1).astype(int)
raw = np.round(np.nan_to_num(A["peak_raw"], nan=-9) * 100).astype(int)
dom = np.where(np.isfinite(A["p2"]) & (A["p2"] > 0), A["p1"] / np.where(A["p2"] > 0, A["p2"], 1), np.inf)
octf = A["octave"] == 1
q = np.nan_to_num(A["q_v1"], nan=0.0)
dur, mh = A["dur_s"], A["med_h"]
rider = np.nan_to_num(A["rider_share"], nan=0.0) >= 0.2
moto = per & (np.nan_to_num(A["rider_moto"], nan=0.0) >= 0.8)

# completeness and consistency against first_pass.py (first_pass_summary.json)
v1 = fin & (q >= Q1) & (dur >= 3) & (mh >= 0.08)
nof = fin & ~octf
chk = {"tracks_all_classes": int(n_all), "by_class": {c: int((cls == c).sum()) for c in np.unique(cls)},
       "person": int(per.sum()), "crossers": int(cross.sum()), "crossers_v1_valid": int((cross & v1).sum()),
       "footpath": int((per & ~cross).sum()), "footpath_v1_valid": int((per & ~cross & v1).sum()),
       "q_equals_p1_when_no_octave_share": float(np.mean(np.isclose(A["q_v1"][nof], A["p1"][nof], rtol=1e-3))),
       "cad_equals_raw_when_no_octave_share": float(np.mean(code[nof] == raw[nof])),
       "person_riders_share": float(rider[per].mean()), "moto_riders": int(moto.sum())}
print("CHECK", json.dumps(chk), flush=True)


def edges(sel, m, okv1):
    hi = int(round((2.7 - m) * 100))
    lo = int(round((1.3 + m) * 100))
    c = np.bincount(np.clip(code[sel] - 100, 0, None), minlength=200)  # index = centi-Hz - 100
    lo_n = c[: lo - 100 + 10].sum()  # includes halved v1-octave values below L (conservative)
    hi_n = c[hi - 100 - 9: hi - 100 + 1].sum()
    mid_n = c[lo - 100 + 10: hi - 100 - 9].sum()
    npts_mid = (hi - 9) - (lo + 10)
    d = lo_n / 0.10, mid_n / (npts_mid * 0.01), hi_n / 0.10
    return d, int(lo_n), int(mid_n), int(hi_n), bool(d[0] <= d[1] and d[2] <= d[1])


base = {}
for m in MS:
    inb = fin & (raw >= int(round((1.3 + m) * 100))) & (raw <= int(round((2.7 - m) * 100)))
    for o in OCT:
        base[(m, o)] = inb if o == "v1" else (inb & ~octf)
rows = []
cls_masks = {c: cls == c for c in ("car", "bus", "truck", "bicycle", "motorcycle")}
pers_ok = per & ~rider
for qq, m, o, dd, du, hh in itertools.product(QS, MS, OCT, DOMS, DURS, HS):
    val = base[(m, o)] & (q >= qq) & (dom >= dd) & (dur >= du) & (mh >= hh)
    r = {"q": round(qq, 2), "m": m, "octave": o, "dom": dd, "dur": du, "h": hh}
    pv = val & pers_ok
    r["n_person_valid"] = int(pv.sum())
    r["n_crossers_valid"] = int((pv & cross).sum())
    r["n_footpath_valid"] = int((pv & ~cross).sum())
    ok3 = True
    for c, cm in cls_masks.items():
        r[f"fv_{c}"] = float(val[cm].mean())
        d, a, b, e, ok = edges(val & cm, m, o == "v1")
        r[f"edge_{c}"] = f"{d[0]:.0f}/{d[1]:.0f}/{d[2]:.0f}"
        r[f"edgeok_{c}"] = ok
        if c in ("car", "bus", "truck"):
            ok3 = ok3 and ok and r[f"fv_{c}"] <= 0.01
    r["crit3"] = ok3
    d, a, b, e, ok = edges(pv, m, o == "v1")
    r["edge_person"] = f"{d[0]:.0f}/{d[1]:.0f}/{d[2]:.0f}"
    r["crit4"] = ok
    r["moto_rider_valid_rate"] = float(val[moto].mean())
    rows.append(r)
import pandas as pd  # noqa: E402
pd.DataFrame(rows).to_csv(remade("step_frequency/candidates_footage.csv"), index=False)
json.dump(chk, open(remade("step_frequency/completeness.json"), "w"), indent=1)
print("candidates", len(rows), flush=True)

"""Step-frequency features of every picked Argoverse 2 track (10 Hz; window and full geometry), from the box files of
av2_chain.py. features() is the one of candidates_synthetic_lidar.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN, remade  # noqa: E402
import cadence_box as cb  # noqa: E402

E = RUN / "argoverse2"


def features(t, w, h, fps):  # as track_features.py features(), without the spectrum copy
    fmax = min(4.5, 0.45 * fps)
    freqs = np.arange(0.5, fmax, 0.01)
    P = (cb.spectrum(t, cb.detrend(t, np.log(w / h)), freqs) + cb.spectrum(t, cb.detrend(t, np.log(w)), freqs)) / 2
    med = float(np.median(P)) or 1e-12
    band = (freqs >= 1.3) & (freqs <= 2.7)
    loc = np.r_[False, (P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:]), False] & band
    idx = np.where(loc)[0]
    top = idx[np.argsort(P[idx])[::-1][:3]] if len(idx) else []
    out = {"p1": np.nan, "p2": np.nan, "octave": 0, "peak_raw": np.nan}
    if len(top):
        i = top[0]
        out["p1"] = float(P[i] / med)
        if len(top) > 1:
            out["p2"] = float(P[top[1]] / med)
        f = freqs[i]
        out["peak_raw"] = float(f)
        jh = int(np.argmin(np.abs(freqs - f / 2)))
        if f / 2 >= 1.3 and P[jh] >= 0.5 * P[i]:
            out["octave"] = 1
    return out


rows = []
for g in ("window", "full"):
    T = pd.read_csv(E / "results" / f"tracks_{g}_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
    suffix = "_window" if g == "window" else ""
    for log, q in T.groupby("log"):
        d = pd.read_csv(E / "seq" / "r10" / log / f"crowd_yolo_botsort_bbox{suffix}.csv")
        d = d[d["yolo-id"] == 0]
        d["uid"] = d["unique-id"].astype(str)
        for pid in q.prediction_track_id:
            k = d[d.uid == pid].sort_values("frame-count")
            t = k["frame-count"].to_numpy(float) / 10.0
            w, h = k.width.to_numpy(float), k.height.to_numpy(float)
            dur = float(t[-1] - t[0]) if len(t) else 0.0
            r = {"geometry": g, "log": log, "prediction_track_id": pid, "n": len(t), "dur": dur,
                 "med_h": float(np.median(h)) if len(h) else np.nan}
            if len(t) >= 10:
                cad, qq = cb.cadence(t, w, h, 10.0)
                r.update(cad=cad, q=qq, **features(t, w, h, 10.0))
            else:
                r.update(cad=np.nan, q=0.0, p1=np.nan, p2=np.nan, octave=0, peak_raw=np.nan)
            rows.append(r)
pd.DataFrame(rows).to_csv(remade("lidar/av2_step_frequency.csv"), index=False)
print("rows", len(rows))

"""Step-frequency features of every picked Argoverse 2 track (10 Hz; window and full geometry), from the box files of
av2_chain.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN, remade  # noqa: E402
from utils.step_frequency.spectrum import spectral_features, step_frequency  # noqa: E402

E = RUN / "argoverse2"


def spectrum_of(t, w, h, fps):
    features, _ = spectral_features(t, w, h, fps)
    return {k: features[k] for k in ("p1", "p2", "octave", "peak_raw")}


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
                cad, qq = step_frequency(t, w, h, 10.0)
                r.update(cad=cad, q=qq, **spectrum_of(t, w, h, 10.0))
            else:
                r.update(cad=np.nan, q=0.0, p1=np.nan, p2=np.nan, octave=0, peak_raw=np.nan)
            rows.append(r)
pd.DataFrame(rows).to_csv(remade("lidar/av2_step_frequency.csv"), index=False)
print("rows", len(rows))

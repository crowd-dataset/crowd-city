"""Check on Waymo: companion rule (utils/crossing/companions.py)
on the 193 out-of-sample tracks; model error (estimate -
lidar reference) for accompanied vs alone, recording-bootstrap CI. Writes waymo_companion.csv, waymo_companion.json."""
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
from utils.crossing.track_joining import join_track_pieces  # noqa: E402
from utils.crossing.companions import companions, VARIANTS  # noqa: E402

# The calibration's track ids are the raw tracker ids (193/193 found raw, 174/193 after joining): raw tracks by
# default.
JOIN = "--joined" in sys.argv
SUF = "_joined" if JOIN else ""
diag = pickle.load(open(INPUTS / "lidar/waymo/waymo_diagnostics.pickle", "rb"))
recs = pd.concat([pd.DataFrame(diag["roles"][r]["records"]) for r in ("training_cross_validation",
                                                                      "untouched_validation_test")])
recs["prediction_track_id"] = recs.prediction_track_id.astype(str)
rows, idfound = [], {"raw": 0, "joined": 0}
for src, g in recs.groupby("source_id"):
    f = next((INPUTS / "lidar/waymo/boxes").glob(f"*/{src}/crowd_yolo_botsort_bbox.csv"))
    raw = pl.read_csv(f).filter(pl.col("confidence") >= 0.7)
    j = (join_track_pieces(raw, 10.0) if JOIN else raw).filter(pl.col("yolo-id") == 0).to_pandas()
    ids = set(g.prediction_track_id)
    idfound["raw"] += len(ids & set(raw.filter(pl.col("yolo-id") == 0)["unique-id"].cast(str).to_list()))
    idfound["joined"] += len(ids & set(j["unique-id"].astype(str)))
    d = pd.DataFrame({"tid": j["unique-id"].astype(str), "f": j["frame-count"].astype(int), "x": j["x-center"],
                      "y": j["y-center"], "h": j["height"]}).drop_duplicates(["tid", "f"])
    for r in companions(d, sorted(ids), 3.0, 2.0):
        r["source_id"] = src
        rows.append(r)
C = pd.DataFrame(rows).rename(columns={"track": "prediction_track_id"})
W = recs.merge(C, on=["source_id", "prediction_track_id"], how="left")
W.to_csv(remade(f"lidar/waymo_companion{SUF}.csv"), index=False)
rng = np.random.default_rng(20261215)
srcs = W.source_id.unique()
res = {"boxes": "joined" if JOIN else "raw", "tracks": int(len(W)),
       "found_in_joined_boxes": int(W.frames.notna().sum()), "id_match": idfound}
for k in VARIANTS:
    a = W[f"comp_{k}"] == 1
    b = W[f"comp_{k}"] == 0
    diff = W.signed_error_mps[a].mean() - W.signed_error_mps[b].mean()
    bs = []
    gi = {s: np.where(W.source_id.to_numpy() == s)[0] for s in srcs}
    for _ in range(2000):
        idx = np.concatenate([gi[s] for s in rng.choice(srcs, len(srcs))])
        w = W.iloc[idx]
        aa = w[f"comp_{k}"] == 1
        bb = w[f"comp_{k}"] == 0
        if aa.sum() and bb.sum():
            bs.append(w.signed_error_mps[aa].mean() - w.signed_error_mps[bb].mean())
    lo, hi = np.quantile(bs, [.025, .975]) if bs else (np.nan, np.nan)
    res[k] = {"accompanied": int(a.sum()), "alone": int(b.sum()),
              "recordings_with_accompanied": int(W[a].source_id.nunique()),
              "mean_err_accompanied": float(W.signed_error_mps[a].mean()),
              "mean_err_alone": float(W.signed_error_mps[b].mean()), "diff": float(diff),
              "ci95": [float(lo), float(hi)], "ref_speed_accompanied": float(W.waymo_reference_speed_mps[a].mean()),
              "ref_speed_alone": float(W.waymo_reference_speed_mps[b].mean()), "void": bool(lo > 0 or hi < 0),
              "underpowered": bool(a.sum() < 10)}
json.dump(res, open(remade(f"lidar/waymo_companion{SUF}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))

"""Whole-video perturbations (perturbation.py) on the 193 out-of-sample Waymo tracks, box
files of inputs/lidar/waymo/boxes (10 Hz, aspect 1.5, no confidence filter, which reproduces the recorded validation
estimates), frozen production model.
Writes waymo_perturbed.csv (one row per track x perturbation)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
import utils.crossing.metrics as M  # noqa: E402
import waymo_calibration as wc  # noqa: E402
from perturbation import video_estimates, PERTURBATIONS, CHECKS  # noqa: E402

M.load_tuned_pipeline_model(INPUTS / "lidar/waymo/crowd_waymo_pipeline_model.json")
assert M._SPEED_MODEL, "frozen model not loaded"
m = wc.load()
m["ref"] = m.waymo_reference_speed_mps.astype(float)
m["est_recorded"] = m.algorithm_estimated_speed_mps.astype(float)
oos = m[m.role.isin(["training_cross_validation", "untouched_validation_test"])].copy()
rows = []
for src, g in oos.groupby("source_id"):
    f = next((INPUTS / "lidar/waymo/boxes").glob(f"*/{src}/crowd_yolo_botsort_bbox.csv"))
    # no confidence filter: reproduces the calibration's recorded estimates exactly (0.7 does not)
    box = M.load_bbox_csv(f)
    want = [M.normalise_id(t) for t in g.prediction_track_id]
    res = video_estimates(box, 10.0, 1.5, src, PERTURBATIONS + CHECKS, want=want)
    for (kind, val), out in res.items():
        for tid, (est, st, vec) in out.items():
            rows.append({"source_id": src, "prediction_track_id": tid, "kind": kind, "value": val, "est": est,
                         "status": st, "x": vec})
    print(src, len(want), flush=True)
T = pd.DataFrame(rows)
fn = [str(v) for v in M._SPEED_MODEL["feature_names"]]
X = pd.DataFrame([v if v is not None else [np.nan] * 12 for v in T.x], columns=fn)
T = pd.concat([T.drop(columns="x"), X], axis=1)
key = oos[["source_id", "prediction_track_id", "role", "ref", "est_recorded"]].copy()
key["prediction_track_id"] = key.prediction_track_id.map(M.normalise_id)
T = T.merge(key, on=["source_id", "prediction_track_id"], how="left")
T.to_csv(remade("lidar/waymo_perturbed.csv"), index=False)
b = T[T.kind == "none"]
for role, d in b.groupby("role"):
    diff = (d.est - d.est_recorded).abs()
    print(role, len(d), "valid", (d.status == "valid").sum(), "median |diff|", diff.median(), "max", diff.max(),
          "r", np.corrcoef(d.est.fillna(0), d.est_recorded)[0, 1])
    print("  exact (|diff| < 1e-6):", int((diff < 1e-6).sum()), "status", d.status.value_counts().to_dict())

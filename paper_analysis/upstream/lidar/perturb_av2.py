"""Whole-video perturbations (perturbation.py) for every associated, valid window-geometry pick of
tracks_window_iou+0.0_r10 of Argoverse 2 (lidar_response.py then takes the primary population of av2_tests.py).
Box files and loading as av2_chain.estimates(): window CSV, confidence >= 0.7, 10 Hz,
aspect = W / 1033."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, RUN, remade  # noqa: E402

E = RUN / "argoverse2"
SEQ = f"{E}/seq/r10"
WIN_H = 1033
import utils.crossing.metrics as M  # noqa: E402
from perturbation import video_estimates, PERTURBATIONS, CHECKS  # noqa: E402

M.load_tuned_pipeline_model(INPUTS / "lidar/waymo/crowd_waymo_pipeline_model.json")
assert M._SPEED_MODEL
T = pd.read_csv(f"{E}/results/tracks_window_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
T = T[(T.associated == 1) & (T.speed_status == "valid")]
rows = []
for log, g in T.groupby("log"):
    meta = json.load(open(f"{SEQ}/{log}/meta.json"))
    box = [r for r in M.load_bbox_csv(f"{SEQ}/{log}/crowd_yolo_botsort_bbox_window.csv") if r.confidence >= 0.7]
    want = [M.normalise_id(t) for t in g.prediction_track_id]
    res = video_estimates(box, 10.0, meta["W"] / WIN_H, log, PERTURBATIONS + CHECKS, want=want)
    rec = dict(zip(g.prediction_track_id.map(M.normalise_id), g.estimate))
    for (kind, val), out in res.items():
        for tid, (est, st, vec) in out.items():
            rows.append({"log": log, "prediction_track_id": tid, "kind": kind, "value": val, "est": est, "status": st,
                         "est_recorded": rec[tid], **{f"f{i}": v for i, v in enumerate(vec or [np.nan] * 12)}})
D = pd.DataFrame(rows)
D.to_csv(remade("lidar/av2_perturbed.csv"), index=False)
b = D[D.kind == "none"]
print("AV2 tracks", len(b), "exact", int(((b.est - b.est_recorded).abs() < 1e-6).sum()), "valid",
      int((b.status == "valid").sum()))

"""The conversion constants for dashcam data.

  kappa_common = AD_L x E_common_X / E_solo_L     (between segments: localities, countries, crowding, wealth)
  kappa_solo   = AD_L x E_solo_X   / E_solo_L     (within a segment: companion contrasts)
AD_L = binned average derivative of the model on the pooled lidar tracks (Waymo 193 + Argoverse 2 30); E_solo_L = the
model's response (elasticity of the mean estimate) to a x0.95/x1.05 change of the lateral motion of the analysed track
alone on those tracks; E_common_X / E_solo_X = the response on the dashcam sample (21,441 reliable crossings) to the
same
change of every pedestrian of the segment / of the track alone (dashcam_perturbed.csv.gz).

Uncertainty: lidar part AD_L / E_solo_L from ONE joint bootstrap over recordings and logs (the resampling of
lidar_response.py,
B = 2000, rerun here with this statistic because its draws were not stored), times independent bootstrap draws over
videos
of the dashcam responses (B = 2000). Alternative constants (sensitivity columns), same draws where they share a part:
  lidar_ratio  = AD_L x E_c_L / E_solo_L (lidar tracks only)
  dashcam      = E_common_X (no lidar anchor)
  roadrule     = AD_roadrule x E_common_X / E_solo_L (road-rule AD: log-normal from lidar_response.json, independent)
  waymo        = AD_W x E_common_X / E_solo_W (Waymo-only joint bootstrap)
  av2          = AD_A x E_common_X / E_solo_A (point only)
  nocorr       = AD_L
Writes conversion_constants.json and conversion_constants_draws.npz."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
import av2_tests  # noqa: E402
import lidar_response  # noqa: E402
import waymo_calibration as wc  # noqa: E402
from waymo_calibration import model_predict  # noqa: E402

B = 2000
L = lidar_response
RESP = json.load(open(INPUTS / "lidar/lidar_response.json"))

# ------------------------------------------------------------------ lidar sets exactly as lidar_response.main
m = wc.load()
m["ref"] = m.waymo_reference_speed_mps.astype(float)
m["est_rec"] = m.algorithm_estimated_speed_mps.astype(float)
m["prediction_track_id"] = m.prediction_track_id.astype(str)
oos = m[m.role.isin(["training_cross_validation", "untouched_validation_test"])]
Ww = L.wide(pd.read_csv(INPUTS / "lidar/waymo_perturbed.csv", dtype={"prediction_track_id": str}), "source_id")
Ww = Ww.merge(oos[["source_id", "prediction_track_id", "ref", "est_rec", "role"]].rename(columns={"source_id": "rec"}),
              on=["rec", "prediction_track_id"])
AV2 = INPUTS / "lidar/av2"
full = pd.read_csv(AV2 / "tracks_full_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
prim = av2_tests.population(pd.read_csv(AV2 / "tracks_window_iou+0.0_r10.csv", dtype={"prediction_track_id": str}),
                            full)
Wa = L.wide(pd.read_csv(INPUTS / "lidar/av2_perturbed.csv", dtype={"prediction_track_id": str}), "log")
Wa = Wa.merge(prim[["log", "prediction_track_id", "ref", "est"]].rename(columns={"log": "rec", "est": "est_rec"}),
              on=["rec", "prediction_track_id"])
SETS = {"pooled": pd.concat([Ww, Wa]), "waymo": Ww, "av2": Wa}


def lid(d):
    ad = wc.avg_derivative_binned(d.ref.to_numpy(), d.est_rec.to_numpy())
    es = np.log(d["est_solo_1.05"].mean() / d["est_solo_0.95"].mean()) / np.log(1.05 / 0.95)
    ec = np.log(d["est_mult_1.05"].mean() / d["est_mult_0.95"].mean()) / np.log(1.05 / 0.95)
    return ad, es, ec


out = {"lidar": {}}
draws = {}
for k, d in SETS.items():
    ad, es, ec = lid(d)
    p = RESP["lidar"][k]["point"]
    assert abs(ad - p["AD_binned_recorded"]) < 1e-12 and abs(es -
                                                             p["E_solo_c_0.95_1.05"]) < 1e-12 and abs(
                                                                 ec - p["E_c_0.95_1.05"]) < 1e-12, k
    o = {"n": int(len(d)), "recordings": int(d.rec.nunique()), "AD": ad, "E_solo": es, "E_c": ec,
         "AD_over_E_solo": ad / es}
    if k != "av2":
        rng = np.random.default_rng({"pooled": 20261241, "waymo": 20261242}[k])
        by = {r: g for r, g in d.groupby("rec")}
        keys = list(by)
        bs = np.array([lid(pd.concat([by[r] for r in rng.choice(keys, len(keys))])) for _ in range(B)])
        draws[f"lidar_{k}"] = bs
        q = bs[:, 0] / bs[:, 1]
        o["AD_over_E_solo_ci95"] = [float(np.quantile(q, .025)), float(np.quantile(q, .975))]
        o["E_solo_ci95"] = [float(np.quantile(bs[:, 1], .025)), float(np.quantile(bs[:, 1], .975))]
    out["lidar"][k] = o

# ------------------------------------------------------------------ dashcam responses (as dashcam_response.py)
T = pd.read_csv(INPUTS / "lidar/dashcam_perturbed.csv.gz", dtype={"track": str})
T = T[T.kind.isin(["mult", "solo", "none"])]
X = T[[f"f{i}" for i in range(12)]].to_numpy(float)
ok = np.isfinite(X).all(1)
T["m"] = np.nan
T.loc[ok, "m"] = model_predict(X[ok])
T["k"] = T.kind + "_" + T.value.map(lambda v: f"{v:g}")
W = T.pivot_table(index=["segment", "track"], columns="k", values="m").add_prefix("e_").reset_index()
W = W.dropna(subset=[c for c in W.columns if c.startswith("e_")])
W["video"] = W.segment.str.rsplit("_", n=2).str[0]
cols = ["e_mult_1.05", "e_mult_0.95", "e_solo_1.05", "e_solo_0.95"]
V = W.groupby("video")[cols].sum()
V["n"] = W.groupby("video").size()
LN = np.log(1.05 / 0.95)


def dash(Vs, w=None):
    s = (Vs[cols].to_numpy() * (1 if w is None else w[:, None])).sum(0)
    return np.log(s[0] / s[1]) / LN, np.log(s[2] / s[3]) / LN   # sums: the n cancels in each ratio of means


ecx, esx = dash(V)
J = json.load(open(INPUTS / "lidar/dashcam_response.json"))["all"]["point"]
assert abs(ecx - J["E_common"]) < 1e-9 and abs(esx - J["E_solo"]) < 1e-9, (ecx, esx)
rng = np.random.default_rng(20261243)
nv = len(V)
dx = np.array([dash(V, rng.multinomial(nv, np.full(nv, 1 / nv)).astype(float)) for _ in range(B)])
draws["dashcam"] = dx
out["dashcam"] = {"tracks": int(len(W)), "segments": int(W.segment.nunique()), "videos": int(nv),
                  "localities": int(json.load(open(INPUTS / "lidar/dashcam_response.json"))["localities"]),
                  "E_common": float(ecx), "E_solo": float(esx), "ratio": float(ecx / esx),
                  "E_common_ci95": [float(np.quantile(dx[:, 0], q)) for q in (.025, .975)],
                  "E_solo_ci95": [float(np.quantile(dx[:, 1], q)) for q in (.025, .975)],
                  "ratio_ci95": [float(np.quantile(dx[:, 0] / dx[:, 1], q)) for q in (.025, .975)]}
cls = pd.read_csv(INPUTS / "lidar/dashcam_response_by_class.csv")
out["dashcam"]["E_common_by_class"] = dict(zip(cls.level, cls.E_common.astype(float)))

# ------------------------------------------------------------------ constants and their draws
lp, lw = draws["lidar_pooled"], draws["lidar_waymo"]
P, Wd, A = out["lidar"]["pooled"], out["lidar"]["waymo"], out["lidar"]["av2"]
rr = RESP["road_rule"]["whole_track_oos_all"]
rr_mu, rr_sg = (np.log(rr["ci95"]["AD_binned"][0]) + np.log(rr["ci95"]["AD_binned"][1])) / 2, \
               (np.log(rr["ci95"]["AD_binned"][1]) - np.log(rr["ci95"]["AD_binned"][0])) / 3.92
rr_d = np.exp(np.random.default_rng(20261244).normal(rr_mu, rr_sg, B))
K = {"common": (P["AD_over_E_solo"] * ecx, lp[:, 0] / lp[:, 1] * dx[:, 0], "AD_L x E_common_X / E_solo_L"),
     "solo": (P["AD_over_E_solo"] * esx, lp[:, 0] / lp[:, 1] * dx[:, 1], "AD_L x E_solo_X / E_solo_L"),
     "transfer_common": (ecx / P["E_solo"], dx[:, 0] / lp[:, 1], "E_common_X / E_solo_L"),
     "transfer_solo": (esx / P["E_solo"], dx[:, 1] / lp[:, 1], "E_solo_X / E_solo_L"),
     "lidar_ratio": (P["AD"] * P["E_c"] / P["E_solo"], lp[:, 0] * lp[:, 2] / lp[:, 1],
                     "AD_L x E_c_L / E_solo_L (lidar tracks only)"), "dashcam": (ecx, dx[:, 0],
                                                                                 "E_common_X (no lidar anchor)"),
     "roadrule": (rr["point"]["AD_binned"] * ecx / P["E_solo"], rr_d * dx[:, 0] / lp[:, 1],
                  "AD_roadrule x E_common_X / E_solo_L"), "waymo": (Wd["AD_over_E_solo"] * ecx, lw[:, 0] / lw[:, 1] *
                                                                    dx[:, 0], "AD_W x E_common_X / E_solo_W"),
     "av2": (A["AD_over_E_solo"] * ecx, None, "AD_A x E_common_X / E_solo_A (point only)")}
out["constants"] = {}
for k, (v, d, desc) in K.items():
    e = {"value": float(v), "definition": desc}
    if d is not None:
        d = d[np.isfinite(d) & (d > 0)]
        e["ci95"] = [float(np.quantile(d, .025)), float(np.quantile(d, .975))]
        e["draws_used"] = int(len(d))
    out["constants"][k] = e
np.savez(remade("lidar/conversion_constants_draws.npz"), **draws)
json.dump(out, open(remade("lidar/conversion_constants.json"), "w"), indent=1)
for k, e in out["constants"].items():
    print(f"{k:16s} {e['value']:.4f} {np.round(e.get('ci95', [np.nan, np.nan]), 4)}")
print(json.dumps(out["dashcam"], indent=1))

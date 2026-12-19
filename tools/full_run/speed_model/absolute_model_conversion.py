"""Lidar accuracy, responses and common-shift constant of the speed model without segment-relative inputs
(fit_absolute_model.py), computed as lidar/lidar_response.py and lidar/conversion_constants.py do for the production
model, on the same tracks and the same perturbed features:
  AD_L      binned average derivative of the out-of-sample estimate on lidar speed (Waymo 193 + Argoverse 2 30 tracks;
            Waymo development tracks: leave-one-video-out estimates; the others: the frozen model)
  E_solo_L, E_c_L   response of the mean estimate to x0.95/x1.05 of the track alone / of every pedestrian (lidar)
  E_common_X        the common response on the dashcam perturbation sample
  K = AD_L x E_common_X / E_solo_L; CI from the joint recording bootstrap x video bootstrap (B = 2000, same seeds).
Every quantity is computed with the production model too and checked against lidar/conversion_constants.json.

Reads INPUTS/lidar/{waymo_perturbed.csv, av2_perturbed.csv, av2/tracks_*_iou+0.0_r10.csv, dashcam_perturbed.csv.gz,
conversion_constants.json} and OUTPUT/speed_model/{absolute_model.json, cv_predictions.csv, fit_check.json}; writes
OUTPUT/remade/lidar/absolute_model_conversion.json."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, OUTPUT, REPO, remade  # noqa: E402
sys.path.insert(0, str(REPO / "tools"))
import av2_tests  # noqa: E402
import speed_estimation_harness as H  # noqa: E402
import waymo_calibration as wc  # noqa: E402  (production model, binned average derivative)

B = 2000
LN = np.log(1.05 / 0.95)
SM = OUTPUT / "speed_model"
MODEL = json.load(open(SM / "absolute_model.json"))
COMP = MODEL["components"]


def absolute(X):
    """Frozen absolute model on a feature matrix in production order (column 0: compensated robust speed proxy)."""
    return np.array([H.component_prediction(types.SimpleNamespace(compensated_robust_speed_proxy_mps=v), COMP)
                     for v in X[:, 0]])


MODELS = {"production": wc.model_predict, "absolute": absolute}


def wide(T, rec, fcols, model):
    X = T[fcols].to_numpy(float)
    ok = np.isfinite(X).all(1)
    T = T.copy()
    T["m"] = np.nan
    T.loc[ok, "m"] = MODELS[model](X[ok])
    T["k"] = T.kind + "_" + T.value.map(lambda v: f"{v:g}")
    W = T.pivot_table(index=[rec, "prediction_track_id"], columns="k", values="m").add_prefix("est_")
    return W.reset_index().rename(columns={rec: "rec"})


WP = pd.read_csv(INPUTS / "lidar/waymo_perturbed.csv", dtype={"prediction_track_id": str})
AP = pd.read_csv(INPUTS / "lidar/av2_perturbed.csv", dtype={"prediction_track_id": str})
full = pd.read_csv(INPUTS / "lidar/av2/tracks_full_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
prim = av2_tests.population(pd.read_csv(INPUTS / "lidar/av2/tracks_window_iou+0.0_r10.csv",
                                        dtype={"prediction_track_id": str}), full)
CV = pd.read_csv(SM / "cv_predictions.csv", dtype={"prediction_track_id": str})
FN = [c for c in WP.columns if c not in ("source_id", "prediction_track_id", "kind", "value", "est", "status", "role",
                                         "ref", "est_recorded")]
assert len(FN) == 12 and FN[0] == "compensated_robust_speed_proxy_mps"


def lidar_sets(model):
    key = WP[WP.kind == "none"][["source_id", "prediction_track_id", "role", "ref", "est_recorded"]].rename(
        columns={"source_id": "rec"})
    Ww = wide(WP, "source_id", FN, model).merge(key, on=["rec", "prediction_track_id"])
    Wa = wide(AP, "log", [f"f{i}" for i in range(12)], model).merge(
        prim[["log", "prediction_track_id", "ref", "est"]].rename(columns={"log": "rec", "est": "est_recorded"}),
        on=["rec", "prediction_track_id"])
    if model == "production":
        Ww["est_rec"], Wa["est_rec"] = Ww.est_recorded, Wa.est_recorded
    else:
        cv = CV.set_index(["source_id", "prediction_track_id"]).cv_estimate
        Ww["est_rec"] = [cv.get((r, t), np.nan) if ro == "training_cross_validation" else e for r, t, ro, e in
                         zip(Ww.rec, Ww.prediction_track_id, Ww.role, Ww["est_none_1"])]
        Wa["est_rec"] = Wa["est_none_1"]
    return pd.concat([Ww, Wa]).dropna(subset=["est_rec"])


def lid(d):
    ad = wc.avg_derivative_binned(d.ref.to_numpy(), d.est_rec.to_numpy())
    es = np.log(d["est_solo_1.05"].mean() / d["est_solo_0.95"].mean()) / LN
    ec = np.log(d["est_mult_1.05"].mean() / d["est_mult_0.95"].mean()) / LN
    return ad, es, ec


DP = pd.read_csv(INPUTS / "lidar/dashcam_perturbed.csv.gz", dtype={"track": str})
DP = DP[DP.kind.isin(["mult", "solo", "none"])]
DCOLS = ["e_mult_1.05", "e_mult_0.95", "e_solo_1.05", "e_solo_0.95"]


def dashcam_videos(model):
    X = DP[[f"f{i}" for i in range(12)]].to_numpy(float)
    ok = np.isfinite(X).all(1)
    T = DP.copy()
    T["m"] = np.nan
    T.loc[ok, "m"] = MODELS[model](X[ok])
    T["k"] = T.kind + "_" + T.value.map(lambda v: f"{v:g}")
    W = T.pivot_table(index=["segment", "track"], columns="k", values="m").add_prefix("e_").reset_index()
    W = W.dropna(subset=[c for c in W.columns if c.startswith("e_")])
    W["video"] = W.segment.str.rsplit("_", n=2).str[0]
    return W.groupby("video")[DCOLS].sum()


def dash(V, w=None):
    s = (V[DCOLS].to_numpy() * (1 if w is None else w[:, None])).sum(0)
    return np.log(s[0] / s[1]) / LN, np.log(s[2] / s[3]) / LN


def main():
    out = {}
    for model in ("production", "absolute"):
        P = lidar_sets(model)
        ad, es, ec = lid(P)
        rng = np.random.default_rng(20261241)
        by = {r: g for r, g in P.groupby("rec")}
        keys = list(by)
        lp = np.array([lid(pd.concat([by[r] for r in rng.choice(keys, len(keys))])) for _ in range(B)])
        V = dashcam_videos(model)
        ecx, esx = dash(V)
        rng = np.random.default_rng(20261243)
        nv = len(V)
        dx = np.array([dash(V, rng.multinomial(nv, np.full(nv, 1 / nv)).astype(float)) for _ in range(B)])
        k = ad / es * ecx
        kd = lp[:, 0] / lp[:, 1] * dx[:, 0]
        kd = kd[np.isfinite(kd) & (kd > 0)]
        lo, hi = np.quantile(kd, [.025, .975])
        out[model] = {
            "lidar": {"n": int(len(P)), "recordings": int(P.rec.nunique()), "AD": ad, "E_solo": es, "E_c": ec,
                      "AD_ci95": list(np.quantile(lp[:, 0], [.025, .975])),
                      "r_estimate_lidar": float(np.corrcoef(P.ref, P.est_rec)[0, 1]),
                      "rmse_mps": float(np.sqrt(np.mean((P.est_rec - P.ref) ** 2)))},
            "dashcam": {"videos": nv, "E_common": float(ecx), "E_solo": float(esx),
                        "E_common_ci95": list(np.quantile(dx[:, 0], [.025, .975]))},
            "common_shift": {"value": float(k), "ci95": [float(lo), float(hi)], "draws_used": int(len(kd)),
                             "lognormal_mu": float(np.log(k)),
                             "lognormal_sigma": float((np.log(hi) - np.log(lo)) / 3.92),
                             "definition": "AD_L x E_common_X / E_solo_L"}}
    stored = json.load(open(INPUTS / "lidar/conversion_constants.json"))
    sp, pr = stored["lidar"]["pooled"], out["production"]
    chk = {"AD": (pr["lidar"]["AD"], sp["AD"]), "E_solo": (pr["lidar"]["E_solo"], sp["E_solo"]),
           "E_c": (pr["lidar"]["E_c"], sp["E_c"]), "E_common_X": (pr["dashcam"]["E_common"],
                                                                  stored["dashcam"]["E_common"]),
           "K": (pr["common_shift"]["value"], stored["constants"]["common"]["value"]),
           "K_ci": (pr["common_shift"]["ci95"], stored["constants"]["common"]["ci95"])}
    for name in ("AD", "E_solo", "E_c", "E_common_X", "K"):
        assert abs(chk[name][0] - chk[name][1]) < 1e-6, name
    fit = json.load(open(SM / "fit_check.json"))
    result = {"description": "Speed model without segment-relative inputs (sensitivity): lidar accuracy, responses "
                             "and common-shift constant, computed as for the production model on the same lidar "
                             "tracks and stored perturbed features; the production model's values recomputed by the "
                             "same code equal the stored ones (checks).",
              "model": {"candidate": "bounded_variance_calibration", "spec": MODEL["spec"],
                        "sha256_of_model_json": fit["sha256"], "waymo_cross_validation": fit["cv_recomputed"],
                        "waymo_untouched_test": fit["untouched_test"],
                        "selection_rule": "lowest cross-validated RMSE among qualified candidates of the Waymo "
                                          "calibration (fit_report.json) with no input relative to the segment"},
              "absolute": out["absolute"], "production": out["production"], "checks_production_vs_stored": chk}
    json.dump(result, open(remade("lidar/absolute_model_conversion.json"), "w"), indent=1, default=float)
    print(json.dumps(out["absolute"], indent=1, default=float))


if __name__ == "__main__":
    main()

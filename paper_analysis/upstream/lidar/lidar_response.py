"""Response of the speed model on the lidar tracks (Waymo 193 out-of-sample + Argoverse 2 primary window 30 = 223).

lidar: response of the frozen model to a speed change common to every pedestrian of the video (perturbation.py;
      waymo_perturbed.csv from perturb_waymo.py, av2_perturbed.csv from perturb_av2.py). The model output used is the
      ungated production prediction from the recomputed feature vector (equal to the pipeline's estimate where the
      track passes the gates; the calibration population was not gated either).
      Summaries (recording bootstrap, B = 2000):
        E_mean(f)   = ln(mean est_f / mean est_1) / ln f          response of a mean, relative (elasticity)
        E_c         = central version from f = 0.95 and 1.05 (and 0.90 / 1.10)
        D_mult(f)   = (mean est_f - mean est_1) / ((f - 1) mean lidar ref)   same, in absolute units (m/s per m/s)
        D_add       = (mean est_{+dv} - mean est_{-dv}) / (2 dv)              additive common shift (dv = 0.05, 0.10)
within_between: est on within-recording deviation of lidar speed and on the recording mean (pooled with a dataset
dummy,
and per
      dataset); recorded out-of-sample estimates (Waymo calibration CV/validation, AV2 chain). Plus the average
      derivative (binned definition) on Waymo road-rule picks, out-of-sample tracks only.
Writes lidar_response.json, lidar_response_tracks.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402
import av2_tests  # noqa: E402
import waymo_calibration as wc  # noqa: E402

B, SEED = 2000, 20261216
FN = wc.FN
MULT = [0.90, 0.95, 1.05, 1.10]
ADD = [-0.10, -0.05, 0.05, 0.10]


def wide(T, rec_col):
    """One row per track: est_<kind>_<value> (ungated model on the recomputed features), status at baseline."""
    T = T.copy()
    fcols = [c for c in T.columns if c in FN] or [f"f{i}" for i in range(12)]
    X = T[fcols].to_numpy(float)
    ok = np.isfinite(X).all(1)
    T["m"] = np.nan
    T.loc[ok, "m"] = wc.model_predict(X[ok])
    # duration channel (feature level): common x f and the track's duration / f (a faster walker is in view for less
    # time if the stretch it is seen on is fixed); only for the mult rows
    Xd = X.copy()
    mu = (T.kind == "mult").to_numpy()
    Xd[mu, 10] = Xd[mu, 10] / T.value.to_numpy()[mu]
    T["md"] = np.nan
    okd = ok & mu
    T.loc[okd, "md"] = wc.model_predict(Xd[okd])
    T["k"] = T.kind + "_" + T.value.map(lambda v: f"{v:g}")
    W = T.pivot_table(index=[rec_col, "prediction_track_id"], columns="k", values="m").add_prefix("est_")
    Wd = T[mu].pivot_table(index=[rec_col, "prediction_track_id"], columns="k", values="md").add_prefix("estdur_")
    W = W.join(Wd)
    st = T[T.kind == "none"].set_index([rec_col, "prediction_track_id"])[["status", "est"]].rename(
        columns={"status": "status0", "est": "est_pipeline0"})
    return W.join(st).reset_index().rename(columns={rec_col: "rec"})


def summ(d):
    m0 = d.est_none_1.mean()
    o = {"n": int(len(d)), "recordings": int(d.rec.nunique()), "mean_est": m0, "mean_ref": d.ref.mean()}
    for f in MULT:
        mf = d[f"est_mult_{f:g}"].mean()
        o[f"E_mean_{f:g}"] = np.log(mf / m0) / np.log(f)
        o[f"D_mult_{f:g}"] = (mf - m0) / ((f - 1) * d.ref.mean())
        o[f"E_track_mean_{f:g}"] = float(np.mean(np.log(d[f"est_mult_{f:g}"] / d.est_none_1) / np.log(f)))
    o["E_c_0.95_1.05"] = np.log(d["est_mult_1.05"].mean() / d["est_mult_0.95"].mean()) / np.log(1.05 / 0.95)
    o["E_c_0.90_1.10"] = np.log(d["est_mult_1.1"].mean() / d["est_mult_0.9"].mean()) / np.log(1.10 / 0.90)
    o["D_mult_c_0.95_1.05"] = (d["est_mult_1.05"].mean() - d["est_mult_0.95"].mean()) / (0.10 * d.ref.mean())
    o["D_add_0.05"] = (d["est_add_0.05"].mean() - d["est_add_-0.05"].mean()) / 0.10
    o["D_add_0.10"] = (d["est_add_0.1"].mean() - d["est_add_-0.1"].mean()) / 0.20
    o["E_solo_c_0.95_1.05"] = np.log(d["est_solo_1.05"].mean() / d["est_solo_0.95"].mean()) / np.log(1.05 / 0.95)
    o["D_solo_c_0.95_1.05"] = (d["est_solo_1.05"].mean() - d["est_solo_0.95"].mean()) / (0.10 * d.ref.mean())
    o["ratio_common_over_solo"] = o["E_c_0.95_1.05"] / o["E_solo_c_0.95_1.05"]
    o["E_c_with_duration_over_f"] = np.log(d["estdur_mult_1.05"].mean() / d["estdur_mult_0.95"].mean()) / np.log(1.05 /
                                                                                                                 0.95)
    if "est_cum_1.05" in d:
        o["E_c_cum_0.95_1.05"] = np.log(d["est_cum_1.05"].mean() / d["est_cum_0.95"].mean()) / np.log(1.05 / 0.95)
    if "est_height_1.05" in d:
        o["E_height_c_box_level"] = np.log(d["est_height_1.05"].mean() / d["est_height_0.95"].mean()) / np.log(1.05 /
                                                                                                               0.95)
    o["AD_binned_recorded"] = wc.avg_derivative_binned(d.ref.to_numpy(), d.est_rec.to_numpy())
    o["AD_times_ratio_common_over_solo"] = o["AD_binned_recorded"] * o["ratio_common_over_solo"]
    o["AD_binned_production_model"] = wc.avg_derivative_binned(d.ref.to_numpy(), d.est_none_1.to_numpy())
    return {k: float(v) if not isinstance(v, int) else v for k, v in o.items()}


def boot(d, fn, rng):
    by = {k: g for k, g in d.groupby("rec")}
    keys = list(by)
    out = []
    for _ in range(B):
        out.append(fn(pd.concat([by[k] for k in rng.choice(keys, len(keys))])))
    o = pd.DataFrame(out)
    return {k: [float(o[k].quantile(.025)), float(o[k].quantile(.975))] for k in o if k not in ("n", "recordings")}


def regress3(d, pooled):
    """est = a + b_w (ref - rec mean) + b_b rec mean [+ dataset dummy]."""
    g = d.groupby("rec").ref.transform("mean")
    cols = [np.ones(len(d)), d.ref - g, g]
    if pooled:
        cols.append((d.ds == "av2").astype(float))
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, d.est_rec.to_numpy(), rcond=None)[0]
    multi = d.groupby("rec").size()
    return {"b_within": float(b[1]), "b_between_recording_mean": float(b[2]), "n": int(len(d)),
            "recordings": int(d.rec.nunique()), "recordings_with_2plus": int((multi >= 2).sum()),
            "tracks_in_multi_recordings": int(multi[multi >= 2].sum()),
            "sd_rec_mean_ref": float(d.groupby("rec").ref.mean().std()), "sd_within_ref": float((d.ref - g).std())}


def main():
    rng = np.random.default_rng(SEED)
    # Waymo
    m = wc.load()
    m["ref"] = m.waymo_reference_speed_mps.astype(float)
    m["est_rec"] = m.algorithm_estimated_speed_mps.astype(float)
    m["prediction_track_id"] = m.prediction_track_id.astype(str)
    oos = m[m.role.isin(["training_cross_validation", "untouched_validation_test"])]
    Ww = wide(pd.read_csv(INPUTS / "lidar/waymo_perturbed.csv", dtype={"prediction_track_id": str}), "source_id")
    Ww = Ww.merge(oos[["source_id", "prediction_track_id", "ref", "est_rec",
                       "role"]].rename(columns={"source_id": "rec"}), on=["rec", "prediction_track_id"])
    Ww["ds"] = "waymo"
    chk = Ww[Ww.status0 == "valid"]
    rep = {"check_ungated_equals_pipeline_where_valid_max_abs": float((chk.est_none_1 -
                                                                       chk.est_pipeline0).abs().max()),
           "check_waymo_validation_production_equals_recorded_max_abs": float(
               (Ww[Ww.role == "untouched_validation_test"].est_none_1 -
                Ww[Ww.role == "untouched_validation_test"].est_rec).abs().max())}
    sets = {"waymo": Ww}
    # Argoverse 2 (primary window population of av2_tests.py)
    p = INPUTS / "lidar/av2_perturbed.csv"
    if p.exists():
        full = pd.read_csv(INPUTS / "lidar/av2/tracks_full_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
        prim = av2_tests.population(pd.read_csv(INPUTS / "lidar/av2/tracks_window_iou+0.0_r10.csv",
                                                dtype={"prediction_track_id": str}), full)
        Wa = wide(pd.read_csv(p, dtype={"prediction_track_id": str}), "log")
        Wa = Wa.merge(prim[["log", "prediction_track_id", "ref", "est"]].rename(columns={"log": "rec",
                                                                                         "est": "est_rec"}),
                      on=["rec", "prediction_track_id"])
        Wa["ds"] = "av2"
        Wa["role"] = "av2_primary"
        rep["check_av2_baseline_equals_recorded_max_abs"] = float((Wa.est_pipeline0 - Wa.est_rec).abs().max())
        sets["av2"] = Wa
        sets["pooled"] = pd.concat([Ww, Wa])
        sets["truly_out_of_sample_waymo_validation_plus_av2"] = pd.concat([Ww[Ww.role == "untouched_validation_test"],
                                                                           Wa])
    sets["waymo_valid_at_baseline_only"] = Ww[Ww.status0 == "valid"]
    # how track duration varies with walking speed in the lidar data (within recording; log-log)
    dd = sets.get("pooled", Ww).copy()
    dur = pd.read_csv(INPUTS / "lidar/waymo_perturbed.csv", dtype={"prediction_track_id": str})
    dur = dur[dur.kind == "none"][["source_id", "prediction_track_id",
                                   "duration_seconds"]].rename(columns={"source_id": "rec"})
    if (INPUTS / "lidar/av2_perturbed.csv").exists():
        da = pd.read_csv(INPUTS / "lidar/av2_perturbed.csv", dtype={"prediction_track_id": str})
        da = da[da.kind == "none"][["log", "prediction_track_id", "f10"]].rename(columns={"log": "rec",
                                                                                          "f10": "duration_seconds"})
        dur = pd.concat([dur, da])
    dd = dd.merge(dur, on=["rec", "prediction_track_id"])
    ly, lx = np.log(dd.duration_seconds), np.log(dd.ref)
    rep["duration_vs_speed_loglog_slope_pooled"] = float(wc.ols(lx.to_numpy(), ly.to_numpy())[0])
    wy = ly - ly.groupby(dd.rec).transform("mean")
    wx = lx - lx.groupby(dd.rec).transform("mean")
    rep["duration_vs_speed_loglog_slope_within_recording"] = float((wx * wy).sum() / (wx ** 2).sum())
    rep["lidar"] = {}
    for k, d in sets.items():
        rep["lidar"][k] = {"point": summ(d), "ci95": boot(d, summ, rng)}
    pd.concat(sets[k] for k in sets if k in ("waymo", "av2")).to_csv(remade("lidar/lidar_response_tracks.csv"),
                                                                     index=False)
    # within and between recordings
    rep["within_between"] = {}
    for k in [x for x in ("waymo", "av2", "pooled") if x in sets]:
        d = sets[k]
        f = lambda s: regress3(s, k == "pooled")  # noqa: E731
        rep["within_between"][k] = {"point": f(d), "ci95": boot(d, f, rng)}
    # Road-rule picks, Waymo, out-of-sample tracks only (not among the production model's 166 training tracks)
    fit = m[m.role == "training_fit"][["source_id", "prediction_track_id"]].astype(str)
    fitset = set(map(tuple, fit.to_numpy()))
    rr = {}
    for split in ("training", "validation"):
        s = pd.read_csv(INPUTS / f"lidar/waymo/segmentation_evaluation_{split}.csv", low_memory=False)
        s = s[s.road_crossing.astype(int) == 1].copy()
        s["oos"] = [(a, str(b)) not in fitset for a, b in zip(s.source_id, s.prediction_track_id)]
        s["split"] = split
        rr[split] = s
    S = pd.concat(rr.values())
    rep["road_rule"] = {}
    for name, (est, ref) in {"whole_track": ("bbox_speed_mps", "waymo_speed_whole_mps"),
                             "road_restricted": ("segmentation_speed_mps", "waymo_speed_on_road_mps")}.items():
        for sub, q in {"oos_all": S.oos, "validation_split_only": S.split == "validation",
                       "training_split_oos_tracks": (S.split == "training") & S.oos}.items():
            d = S[q].dropna(subset=[est, ref])
            d = pd.DataFrame({"rec": d.source_id, "ref": d[ref].astype(float), "est": d[est].astype(float)})
            fn = lambda x: {"AD_binned": wc.avg_derivative_binned(x.ref.to_numpy(), x.est.to_numpy()),  # noqa: E731
                            "slope": wc.ols(x.ref.to_numpy(), x.est.to_numpy())[0],
                            "r": float(np.corrcoef(x.ref, x.est)[0, 1])}
            rep["road_rule"][f"{name}_{sub}"] = {"n": int(len(d)), "recordings": int(d.rec.nunique()),
                                                 "point": fn(d), "ci95": boot(d, fn, rng)}
    rep["road_rule_note"] = ("road_crossing == 1 in the segmentation evaluation (first version of the road rule); "
                             "estimates = production model on the features stored with it; oos = not one of the 166 "
                             "training_fit tracks (recording may still have contributed other training tracks)")
    json.dump(rep, open(remade("lidar/lidar_response.json"), "w"), indent=1, default=float)
    for k, v in rep["lidar"].items():
        p, c = v["point"], v["ci95"]
        print(f"{k:48s} n {p['n']} E_c {p['E_c_0.95_1.05']:.3f} "
              f"[{c['E_c_0.95_1.05'][0]:.3f},{c['E_c_0.95_1.05'][1]:.3f}] "
              f"E_c10 {p['E_c_0.90_1.10']:.3f} D_mult {p['D_mult_c_0.95_1.05']:.3f} "
              f"[{c['D_mult_c_0.95_1.05'][0]:.3f},{c['D_mult_c_0.95_1.05'][1]:.3f}] "
              f"D_add05 {p['D_add_0.05']:.3f} [{c['D_add_0.05'][0]:.3f},{c['D_add_0.05'][1]:.3f}] "
              f"AD_rec {p['AD_binned_recorded']:.3f} solo {p['E_solo_c_0.95_1.05']:.3f} "
              f"[{c['E_solo_c_0.95_1.05'][0]:.3f},{c['E_solo_c_0.95_1.05'][1]:.3f}] "
              f"ratio {p['ratio_common_over_solo']:.3f} "
              f"[{c['ratio_common_over_solo'][0]:.3f},{c['ratio_common_over_solo'][1]:.3f}] "
              f"E_dur {p['E_c_with_duration_over_f']:.3f} "
              f"[{c['E_c_with_duration_over_f'][0]:.3f},{c['E_c_with_duration_over_f'][1]:.3f}] "
              f"AD_prod {p['AD_binned_production_model']:.3f} cum {p.get('E_c_cum_0.95_1.05', np.nan):.3f} "
              f"height {p.get('E_height_c_box_level', np.nan):.3f}")
    for k, v in rep["within_between"].items():
        p, c = v["point"], v["ci95"]
        print(f"W/B {k:8s} within {p['b_within']:.3f} [{c['b_within'][0]:.3f},{c['b_within'][1]:.3f}] between "
              f"{p['b_between_recording_mean']:.3f} "
              f"[{c['b_between_recording_mean'][0]:.3f},{c['b_between_recording_mean'][1]:.3f}] "
              f"n {p['n']} rec {p['recordings']} multi {p['recordings_with_2plus']}/{p['tracks_in_multi_recordings']}")
    for k, v in rep["road_rule"].items():
        print(f"RR {k:40s} n {v['n']} rec {v['recordings']} AD {v['point']['AD_binned']:.3f} "
              f"{np.round(v['ci95']['AD_binned'], 3)} slope {v['point']['slope']:.3f} r {v['point']['r']:.2f}")
    print({k: v for k, v in rep.items() if k.startswith("check") or k.startswith("duration")})


if __name__ == "__main__":
    main()

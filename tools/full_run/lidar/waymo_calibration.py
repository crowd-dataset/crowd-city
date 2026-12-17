"""Response of the speed model to lidar speed and to box height on the Waymo tracks (frozen model, no refit).

average_derivative: for each raw proxy and the frozen model, on the 193 out-of-sample tracks (166 CV + 27 validation):
OLS slope of
    estimate on lidar reference (global and 1.0-1.8 m/s), average derivative (response of a mean to a uniform shift),
    r, residual SD, recording-mean slope; 95% CIs by recording bootstrap.
common_error: elasticity of the frozen model to box height: features recomputed with all box heights x k (k = 0.95,
1.05).
    The 4 absolute proxies are exactly proportional to 1/box height (speed_estimation_harness.py), so they
    scale by 1/k. Scenario W (whole video: every pedestrian taller/shorter, i.e. a population's stature): source-
    relative log proxies and percentile unchanged. Scenario T (this track only): relative logs shift by -ln k,
    percentile recomputed is not possible without the other tracks -> kept (bound) and noted. q_fit_r2, duration,
    height_ratio are height-invariant.
"""
from __future__ import annotations
import sys
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402

B, SEED = 2000, 20261215
MODEL = json.load(open(INPUTS / "lidar/waymo/production_model.json"))
FN = MODEL["feature_names"]


def tree_pred(X, t):
    L, Rt, f, th, v = (np.asarray(t[k]) for k in ("children_left", "children_right", "feature", "threshold", "value"))
    v = v.reshape(len(L), -1)[:, 0]
    node = np.zeros(len(X), int)
    for _ in range(200):
        leaf = L[node] < 0
        if leaf.all():
            break
        go_left = X[np.arange(len(X)), np.where(leaf, 0, f[node])] <= th[node]
        node = np.where(leaf, node, np.where(go_left, L[node], Rt[node]))
    return v[node]


def model_predict(X):
    base = np.mean([tree_pred(X, t) for t in MODEL["extra_trees"]], axis=0)
    d = base - MODEL["variance_prediction_centre_mps"]
    corr = np.clip((MODEL["variance_expansion_factor"] - 1) * d, -MODEL["variance_correction_cap_mps"],
                   MODEL["variance_correction_cap_mps"])
    return MODEL["variance_target_centre_mps"] + d + corr


def load():
    diag = pickle.load(open(INPUTS / "lidar/waymo/waymo_diagnostics.pickle", "rb"))
    parts = []
    for role in ("training_cross_validation", "untouched_validation_test", "training_fit"):
        d = pd.DataFrame(diag["roles"][role]["records"])
        d["role"] = role
        parts.append(d)
    recs = pd.concat(parts)
    feats = pd.concat([pd.read_csv(INPUTS / f"lidar/waymo/segmentation_evaluation_{s}.csv", low_memory=False)
                       for s in ("training", "validation")])
    feats = feats.drop_duplicates(["source_id", "prediction_track_id"])
    recs["prediction_track_id"] = recs.prediction_track_id.astype(str)
    feats["prediction_track_id"] = feats.prediction_track_id.astype(str)
    m = recs.merge(feats, on=["source_id", "prediction_track_id"], how="left")
    return m


def ols(x, y):
    xm, ym = x.mean(), y.mean()
    b = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
    return b, ym - b * xm


def avg_derivative(x, y, edges=(1.0, 1.8)):
    """Piecewise-linear E[y|x] with breaks at edges (continuous, OLS on hinge basis); average derivative over the
    observed x = response of the mean of y to a uniform small shift of x."""
    Xd = np.column_stack([np.ones_like(x), x] + [np.maximum(x - e, 0) for e in edges])
    beta = np.linalg.lstsq(Xd, y, rcond=None)[0]
    slope_at = beta[1] + sum(beta[2 + i] * (x > e) for i, e in enumerate(edges))
    return float(slope_at.mean())


def avg_derivative_binned(x, y, edges=(1.0, 1.8)):
    """Separate OLS slopes in reference bins <1.0, 1.0-1.8, >1.8, weighted by the
    share of tracks in each bin (reproduces 0.52 [0.37, 0.67] for the frozen model)."""
    b = [-np.inf, *edges, np.inf]
    return float(sum(ols(x[s], y[s])[0] * s.mean() for lo, hi in zip(b[:-1], b[1:])
                     if (s := (x >= lo) & (x < hi)).sum() > 2))


def stats(df, col):
    x, y = df.ref.values, df[col].values
    b, a = ols(x, y)
    mid = (x >= 1.0) & (x <= 1.8)
    bm = ols(x[mid], y[mid])[0]
    res = y - (a + b * x)
    g = df.groupby("source_id")[["ref", col]].mean()
    return {"slope": b, "slope_1.0_1.8": bm, "avg_derivative": avg_derivative_binned(x, y),
            "avg_derivative_hinge": avg_derivative(x, y), "r": np.corrcoef(x, y)[0, 1], "resid_sd": res.std(ddof=2),
            "noise_sd_over_slope": res.std(ddof=2) / b if b > 0 else np.nan, "rec_mean_slope": ols(g.ref.values,
                                                                                                   g[col].values)[0],
            "mean": y.mean()}


def boot(df, col, rng):
    by = {k: d for k, d in df.groupby("source_id")}
    keys = list(by)
    out = []
    for _ in range(B):
        s = pd.concat([by[k] for k in rng.choice(keys, len(keys))])
        try:
            out.append(stats(s, col))
        except Exception:  # noqa: BLE001
            pass
    o = pd.DataFrame(out)
    return {k: [float(o[k].quantile(.025)), float(o[k].quantile(.975))] for k in o}


def main():
    rng = np.random.default_rng(SEED)
    m = load()
    m["ref"] = m.waymo_reference_speed_mps.astype(float)
    m["est"] = m.algorithm_estimated_speed_mps.astype(float)
    X = m[["feature_" + f for f in FN]].to_numpy(float)
    ok = np.isfinite(X).all(1)
    m["model_from_features"] = np.nan
    m.loc[ok, "model_from_features"] = model_predict(X[ok])
    rep = {}
    fit = m[m.role == "training_fit"]
    val = m[m.role == "untouched_validation_test"]
    rep["check_reproduce"] = {
        "training_fit_n": int(len(fit)), "features_found": int(np.isfinite(fit.model_from_features).sum()),
        "max_abs_diff_in_sample": float(np.nanmax(np.abs(fit.model_from_features - fit.est))),
        "validation_n": int(len(val)),
        "max_abs_diff_validation": float(np.nanmax(np.abs(val.model_from_features - val.est))),
        "median_abs_diff_in_sample": float(np.nanmedian(np.abs(fit.model_from_features - fit.est))),
        "corr_in_sample": float(np.corrcoef(fit.model_from_features, fit.est)[0, 1]),
        "note": "features are the versions of the segmentation evaluation, not byte-identical to calibration_v32's"}
    oos = m[m.role.isin(["training_cross_validation", "untouched_validation_test"])].copy()
    proxies = ["raw_speed_proxy_mps", "q_speed_proxy_mps", "robust_speed_proxy_mps",
               "compensated_raw_speed_proxy_mps", "compensated_q_speed_proxy_mps",
               "compensated_robust_speed_proxy_mps", "scene_motion_equivalent_speed_mps"]
    cols = {"frozen_model_oos": "est"} | {p: "feature_" + p for p in proxies}
    AVD = {}
    for name, col in cols.items():
        d = oos.dropna(subset=[col, "ref"])
        d = d[np.isfinite(d[col])]
        AVD[name] = {"n": int(len(d)), "point": {k: float(v) for k, v in stats(d, col).items()},
                     "ci95": boot(d, col, rng)}
    rep["average_derivative"] = AVD
    # elasticity (production model, all 193 tracks with features)
    absi = [FN.index(f) for f in ["compensated_robust_speed_proxy_mps", "raw_speed_proxy_mps", "q_speed_proxy_mps",
                                  "robust_speed_proxy_mps"]]
    reli = [i for i, f in enumerate(FN) if f.startswith("source_relative_log")]
    d = oos[np.isfinite(oos[["feature_" + f for f in FN]].to_numpy(float)).all(1)].copy()
    X0 = d[["feature_" + f for f in FN]].to_numpy(float)
    p0 = model_predict(X0)
    COM = {"n": int(len(d)), "feature_names": FN}
    for scen in ("W_whole_video", "T_track_only"):
        el = {}
        for k in (0.95, 1.05):
            Xk = X0.copy()
            Xk[:, absi] /= k
            if scen == "T_track_only":
                Xk[:, reli] -= np.log(k)
            el[k] = (np.log(model_predict(Xk)) - np.log(p0)) / np.log(k)
        e = (np.log(model_predict(np.where(np.isin(np.arange(12), absi), X0 / 1.05, X0) if scen == "W_whole_video"
                                  else np.column_stack([X0[:, i] / 1.05 if i in absi else (X0[:, i] - np.log(1.05)
                                                                                           if i in reli else X0[:, i])
                                                        for i in range(12)]))) -
             np.log(model_predict(np.where(np.isin(np.arange(12), absi), X0 / 0.95, X0) if scen == "W_whole_video"
                                  else np.column_stack([X0[:, i] / 0.95 if i in absi else (X0[:, i] - np.log(0.95)
                                                                                           if i in reli else X0[:, i])
                                                        for i in range(12)])))) / (np.log(1.05) - np.log(0.95))
        d["el"] = e
        g = d.groupby("source_id").el
        bo = [np.mean(np.concatenate([g.get_group(s).values for s in rng.choice(list(g.groups), len(g.groups))]))
              for _ in range(B)]
        COM[scen] = {"elasticity_mean_central": float(e.mean()), "ci95": [float(np.quantile(bo, .025)),
                                                                          float(np.quantile(bo, .975))],
                     "median": float(np.median(e)), "p10_p90": [float(np.quantile(e, .1)), float(np.quantile(e, .9))],
                     "elasticity_x0.95": float(el[0.95].mean()), "elasticity_x1.05": float(el[1.05].mean()),
                     "share_zero_change": float(np.mean(np.abs(e) < 1e-9)),
                     "mean_prediction_change_pct_for_x1.05": float(100 *
                                                                   (
                                                                       model_predict(
                                                                           np.column_stack([X0[:, i] / 1.05
                                                                                            if i in absi
                                                                                            else (X0[:, i] -
                                                                                                  (np.log(1.05)
                                                                                                   if (i in reli and
                                                                                                       scen ==
                                                                                                       "T_track_only")
                                                                                                   else 0))
                                                                                            for i in range(
                                                                                                12)])).mean() /
                                                                       p0.mean() - 1))}
    # raw proxies: elasticity exactly -1 by construction (proportional to 1/height)
    COM["raw_proxies_elasticity"] = -1.0
    rep["common_error"] = COM
    json.dump(rep, open(remade("lidar/waymo_calibration.json"), "w"), indent=1, default=float)
    print(json.dumps(rep["check_reproduce"], indent=1))
    for k, v in AVD.items():
        p, c = v["point"], v["ci95"]
        print(f"{k:42} n={v['n']} slope {p['slope']:.2f} [{c['slope'][0]:.2f},{c['slope'][1]:.2f}] "
              f"mid {p['slope_1.0_1.8']:.2f} AD {p['avg_derivative']:.2f} hinge {p['avg_derivative_hinge']:.2f} "
              f"[{c['avg_derivative'][0]:.2f},{c['avg_derivative'][1]:.2f}] r {p['r']:.2f} "
              f"sd {p['resid_sd']:.2f} sd/b {p['noise_sd_over_slope']:.2f} recb {p['rec_mean_slope']:.2f} "
              f"[{c['rec_mean_slope'][0]:.2f},{c['rec_mean_slope'][1]:.2f}] mean {p['mean']:.2f}")
    for s in ("W_whole_video", "T_track_only"):
        print(s, {k: v for k, v in COM[s].items()})


if __name__ == "__main__":
    main()

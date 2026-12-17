"""Population funnel, step frequency (first and chosen definition) against lidar speed, and the model-based stature
elasticity (waymo_calibration.py's height perturbation) on Argoverse 2, Waymo and pooled.
Populations as av2_tests.population(); bootstrap over logs / Waymo sequences, 2,000 resamples, seed 20261215."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
import av2_tests as T  # noqa: E402
import candidates_synthetic_lidar as V2  # noqa: E402
import waymo_calibration as WC  # noqa: E402

C = INPUTS / "lidar/av2"
B = 2000


Q1 = V2.Q1


def boot(d, fn, group, rng):
    by = {k: g for k, g in d.groupby(group)}
    keys = list(by)
    out = []
    for _ in range(B):
        s = pd.concat([by[k] for k in rng.choice(keys, len(keys))])
        try:
            v = fn(s)
            if np.isfinite(v):
                out.append(v)
        except Exception:
            pass
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def sf_rows(D, group, rng):
    out = {}
    v1 = D.cad.notna() & (D.q >= Q1) & (D.dur >= 3) & (D.med_h >= 0.08)
    v2 = V2.valid(D, 20.58, 0.10, "v1", 1.0, 3.0, 0.08)
    for tag, v in (("v1", v1), ("v2", v2)):
        dv = D[v]

        def rho(s):
            return stats.spearmanr(s.cad, s.ref)[0]

        out[tag] = {"n_pop": len(D), "n_valid": int(v.sum()), "valid_rate": float(v.mean()),
                    "rho": float(rho(dv)) if len(dv) > 5 else None,
                    "rho_ci": boot(dv, rho, group, rng) if len(dv) > 5 else None}
    return out


def height_elasticity(X):
    absi = [WC.FN.index(f) for f in ["compensated_robust_speed_proxy_mps", "raw_speed_proxy_mps", "q_speed_proxy_mps",
                                     "robust_speed_proxy_mps"]]
    m = np.isin(np.arange(len(WC.FN)), absi)
    # as W_whole_video of waymo_calibration.py
    return (np.log(WC.model_predict(np.where(m, X / 1.05, X))) -
            np.log(WC.model_predict(np.where(m, X / 0.95, X)))) / (np.log(1.05) - np.log(0.95))


def main():
    rng = np.random.default_rng(20261215)
    res = {}
    full = pd.read_csv(INPUTS / "lidar/av2/tracks_full_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
    sf = pd.read_csv(INPUTS / "lidar/av2_step_frequency.csv", dtype={"prediction_track_id": str})
    # Waymo
    m = WC.load()
    m["ref"] = m.waymo_reference_speed_mps.astype(float)
    m["est"] = m.algorithm_estimated_speed_mps.astype(float)
    W = m[m.role.isin(["training_cross_validation", "untouched_validation_test"])].copy()
    XW = W[["feature_" + f for f in WC.FN]].to_numpy(float)
    okw = np.isfinite(XW).all(1)
    W = W[okw].assign(el=height_elasticity(XW[okw]), log=lambda d: "W_" + d.source_id)
    WT = pd.read_csv(INPUTS / "step_frequency/waymo_tracks.csv").assign(log=lambda d: "W_" + d.source_id)
    res["waymo"] = {"elasticity_n": len(W), "elasticity": float(W.el.mean()),
                    "elasticity_ci95": boot(W, lambda s: s.el.mean(), "log", rng), "sf": sf_rows(WT, "log", rng)}
    pooled_sf, pooled_el = [WT], [W[["log", "el"]]]
    for geom, path, kw in (("window", "tracks_window_iou+0.0_r10.csv", {"full": full}),
                           ("full", "tracks_full_iou+0.0_r10.csv", {})):
        Tt = pd.read_csv(C / path, dtype={"prediction_track_id": str})
        a = Tt[Tt.associated == 1]
        d = T.population(Tt, **kw)
        funnel = {"picks": len(Tt), "associated": len(a), "reliable": int((a.speed_status == "valid").sum()),
                  "reliable_ref_0.1_3.5": int(((a.speed_status == "valid") &
                                               a.reference_speed_mps.between(.1, 3.5)).sum()),
                  "final_population": len(d), "reject_reasons_associated": a.reject_reason.value_counts().to_dict(),
                  "logs": int(d.log.nunique()), "cities": d.city.value_counts().to_dict()}
        # step frequency: chain's v1 values against the recomputation (consistency), then v1/v2 on the population
        s = sf[sf.geometry == geom].merge(d[["log", "prediction_track_id", "ref", "cad_hz", "cad_q", "cad_valid"]],
                                          on=["log", "prediction_track_id"])
        cons = {"n": len(s), "max_abs_cad_diff": float((s.cad - s.cad_hz).abs().max()),
                "max_abs_q_diff": float((s.cad_q - s.q).abs().max()),
                "v1_valid_agree": float(((s.cad.notna() & (s.q >= Q1) & (s.dur >= 3) &
                                          (s.med_h >= 0.08)).astype(int) == s.cad_valid).mean())}
        r = {"funnel": funnel, "sf_consistency_with_chain": cons, "sf": sf_rows(s, "log", rng)}
        # model-based elasticity on AV2 features (same model file) and the check that it reproduces the estimate
        X = np.array([[json.loads(f).get(k, np.nan) for k in WC.FN] for f in d.features], float)
        ok = np.isfinite(X).all(1)
        pred = WC.model_predict(X[ok])
        e = d[ok].assign(el=height_elasticity(X[ok]))
        r["model_check"] = {"n": int(ok.sum()),
                            "max_abs_diff_vs_estimate": float(np.abs(pred - d.est.to_numpy()[ok]).max())}
        r["elasticity_n"], r["elasticity"] = len(e), float(e.el.mean())
        r["elasticity_ci95"] = boot(e, lambda q: q.el.mean(), "log", rng)
        r["regression_elasticity_n_cuboid"] = int(d.cuboid_height_m.notna().sum())
        r["cuboid_height_median"] = float(d.cuboid_height_m.median())
        res[f"av2_{geom}"] = r
        if geom == "window":
            pooled_sf.append(s[["log", "ref", "cad", "q", "dur", "med_h", "p1", "p2", "octave", "peak_raw"]])
            pooled_el.append(e[["log", "el"]])
    P = pd.concat(pooled_sf, ignore_index=True)
    E = pd.concat(pooled_el, ignore_index=True)
    res["pooled_window"] = {"sf": sf_rows(P, "log", rng), "elasticity_n": len(E), "elasticity": float(E.el.mean()),
                            "elasticity_ci95": boot(E, lambda s: s.el.mean(), "log", rng)}
    json.dump(res, open(remade("lidar/comparison.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()

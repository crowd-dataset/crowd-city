"""Tests of the speed model on Argoverse 2, specified before the data were seen, on the per-track tables of
av2_chain.py
(inputs/lidar/av2/). Population per row: CROWD detector picks, associated, reliable (speed_status valid),
reference 0.10-3.50 m/s; window row also needs >= 80 % of the track's frames inside the window (from the full
table)."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
import waymo_calibration as wc  # noqa: E402

C = INPUTS / "lidar/av2"
rng = np.random.default_rng(20261215)
B = 2000


def ols(x, y):
    xm, ym = x.mean(), y.mean()
    return ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()


def ad_binned(x, y, edges=(1.0, 1.8)):
    b = [-np.inf, *edges, np.inf]
    return float(sum(ols(x[s], y[s]) * s.mean() for lo, hi in zip(b[:-1], b[1:]) if (s := (x >= lo) & (x < hi)).sum() >
                     2))


def core(d):
    x, y = d.ref.to_numpy(float), d.est.to_numpy(float)
    return {"n": len(d), "AD": ad_binned(x, y), "slope": ols(x, y), "r": float(np.corrcoef(x, y)[0, 1]),
            "mean_err": float((y - x).mean())}


def boot(d, fn, group="log"):
    by = {k: g for k, g in d.groupby(group)}
    keys = list(by)
    out = []
    for _ in range(B):
        s = pd.concat([by[k] for k in rng.choice(keys, len(keys))])
        try:
            out.append(fn(s))
        except Exception:
            pass
    o = pd.DataFrame(out)
    return {k: [float(o[k].quantile(.025)), float(o[k].quantile(.975))] for k in o if k != "n"}


def population(T, full=None):
    d = T[(T.associated == 1) & (T.speed_status == "valid")].copy()
    d = d.rename(columns={"estimate": "est", "reference_speed_mps": "ref"})
    d = d[d.ref.between(0.10, 3.50) & d.est.notna()]
    if full is not None:
        share = full.set_index(["log", "prediction_track_id"]).window_inside_share
        d = d[d.set_index(["log", "prediction_track_id"]).index.map(share.get).fillna(0).to_numpy() >= 0.8]
    return d


def waymo_oos():
    m = wc.load()
    # the same two columns as waymo_calibration.main(), so its "frozen_model_oos" values reproduce
    m["ref"] = m.waymo_reference_speed_mps.astype(float)
    m["est"] = m.algorithm_estimated_speed_mps.astype(float)
    oos = m[m.role.isin(["training_cross_validation", "untouched_validation_test"])]
    return oos[["source_id", "ref", "est"]].dropna().assign(log=lambda d: "W_" + d.source_id)


def main():
    full = pd.read_csv(INPUTS / "lidar/av2/tracks_full_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
    rows, res = [], {}
    for tag, path, kw in (("window (primary)", "tracks_window_iou+0.0_r10.csv", {"full": full}),
                          ("full portrait", "tracks_full_iou+0.0_r10.csv", {}),
                          ("window, IoU -0.1", "tracks_window_iou+0.1_r10.csv", {"full": full}),
                          ("full, IoU -0.1", "tracks_full_iou+0.1_r10.csv", {})):
        T = pd.read_csv(C / path, dtype={"prediction_track_id": str})
        d = population(T, **kw)
        st = json.load(open(C / path.replace("tracks_", "stats_").replace(".csv", ".json")))
        r = {"row": tag, "picks": st["picks"], "associated": st["associated"],
             "association_rate": st["associated"] / max(st["picks"], 1), **core(d)}
        r.update({f"{k}_ci": v for k, v in boot(d, core).items()})

        # (iii) stature elasticity: log(est) on log(cuboid height) + log(ref), cluster bootstrap by log
        def el(s):
            X = np.column_stack([np.ones(len(s)), np.log(s.cuboid_height_m), np.log(s.ref)])
            return {"elasticity": float(np.linalg.lstsq(X, np.log(s.est), rcond=None)[0][1])}

        r["elasticity"] = el(d)["elasticity"]
        r["elasticity_ci"] = boot(d, el)["elasticity"]
        # (iv) step frequency v1
        dv = d[d.cad_valid == 1]
        r["sf_valid_rate"] = float((d.cad_valid == 1).mean())
        r["sf_spearman"] = float(stats.spearmanr(dv.cad_hz, dv.ref)[0]) if len(dv) > 5 else None
        r["sf_spearman_ci"] = boot(dv,
                                   lambda s: {"rho": stats.spearmanr(s.cad_hz,
                                                                     s.ref)[0]})["rho"] if len(dv) > 5 else None
        # (v) error against ego speed, box height, distance
        for v in ("ego_speed_mps", "median_box_h", "distance_m"):
            def f(s, v=v):
                return {"b": ols(s[v].to_numpy(float), (s.est - s.ref).to_numpy(float))}

            r[f"err_slope_{v}"] = f(d)["b"]
            r[f"err_slope_{v}_ci"] = boot(d.dropna(subset=[v]), f)["b"]
        # (vi) city means
        r["cities"] = d.groupby("city").agg(n=("est", "size"), est=("est", "mean"),
                                            ref=("ref", "mean")).round(3).to_dict("index")
        r["distance_median"], r["box_h_median"] = float(d.distance_m.median()), float(d.median_box_h.median())
        rows.append(r)
    # pooled with Waymo's 193 out-of-sample tracks (primary row)
    W = waymo_oos()
    prim = population(pd.read_csv(INPUTS / "lidar/av2/tracks_window_iou+0.0_r10.csv",
                                  dtype={"prediction_track_id": str}), full)
    P = pd.concat([W[["log", "ref", "est"]], prim[["log", "ref", "est"]]])
    res["waymo"] = {**core(W), **{f"{k}_ci": v for k, v in boot(W, core).items()}}
    res["pooled"] = {**core(P), **{f"{k}_ci": v for k, v in boot(P, core).items()}}
    # (vii) rate invariance
    p20 = pd.read_csv(INPUTS / "lidar/av2/rate20_pairs.csv")
    for g, q in p20.groupby("geometry"):
        q = q[(q.status10 == "valid") & (q.status20 == "valid")]
        ratio = (q.estimate20 / q.estimate10)
        res[f"rate20_{g}"] = {"n": len(q), "median_ratio": float(ratio.median()),
                              "ci": boot(q.assign(rt=ratio), lambda s: {"m": s.rt.median()})["m"]}
        qc = p20[(p20.geometry == g) & (p20.cad_valid10 == 1) & (p20.cad_valid20 == 1)]
        if len(qc) > 5:
            rc = qc.cad20 / qc.cad10
            res[f"rate20_sf_{g}"] = {"n": len(qc), "median_ratio": float(rc.median()),
                                     "ci": boot(qc.assign(rt=rc), lambda s: {"m": s.rt.median()})["m"]}
    res["waymo_position_vs_label"] = json.load(open(INPUTS / "lidar/av2/waymo_position_vs_label.json"))
    json.dump({"rows": rows, **res}, open(remade("lidar/av2_tests.json"), "w"), indent=1, default=float)
    print(json.dumps({"rows": rows, **res}, indent=1, default=float)[:8000])


if __name__ == "__main__":
    main()

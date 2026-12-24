"""The speed estimate and the step frequency against lidar speed, on pedestrians of the Waymo Open Dataset and of
Argoverse 2.

summarise() computes the comparison from the detailed tables of the two datasets (one row per pedestrian, with
recording and track identifiers). Those tables are not part of the repository, because the datasets' licences do not
allow it; its results are stored in results/full_run/lidar/ (two numbers per pedestrian, and aggregates).
load() reads the stored results for analysis.py. tools/lidar/summary.py calls summarise().
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from utils.lidar.settings import BOOTSTRAP, SPEED_BINS

SPLITS = {"training_cross_validation": "development", "untouched_validation_test": "waymo_validation"}


def _slope(x, y):
    xm, ym = x.mean(), y.mean()
    return ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()


def average_derivative(x, y, edges=SPEED_BINS):
    """Share-weighted slopes of y on x in the bins of x."""
    b = [-np.inf, *edges, np.inf]
    return float(sum(_slope(x[s], y[s]) * s.mean() for lo, hi in zip(b[:-1], b[1:])
                     if (s := (x >= lo) & (x < hi)).sum() > 2))


def av2_population(tracks, full=None):
    """Detector picks with a lidar track, a reliable estimate and a lidar speed of 0.10-3.50 m/s; full: the table of
    the full frame, to keep tracks with at least 80 % of their frames inside the window."""
    d = tracks[(tracks.associated == 1) & (tracks.speed_status == "valid")].copy()
    d = d.rename(columns={"estimate": "est", "reference_speed_mps": "ref"})
    d = d[d.ref.between(0.10, 3.50) & d.est.notna()]
    if full is not None:
        share = full.set_index(["log", "prediction_track_id"]).window_inside_share
        d = d[d.set_index(["log", "prediction_track_id"]).index.map(share.get).fillna(0).to_numpy() >= 0.8]
    return d


def valid_step_frequency(tracks):
    """Validity of the step frequency (definition of utils/step_frequency/definitions.py) for the lidar tables."""
    raw = np.round(tracks.peak_raw.fillna(-9) * 100)
    dom = np.where(tracks.p2.notna() & (tracks.p2 > 0), tracks.p1 / tracks.p2.where(tracks.p2 > 0, 1), np.inf)
    return (tracks.cad.notna() & (tracks.q >= 20.58) & (raw >= 140) & (raw <= 260) & (dom >= 1.0)
            & (tracks.dur >= 3.0) & (tracks.med_h >= 0.08))


def exponents(d):
    """Elasticity of speed with respect to step frequency from ln f on ln v (its inverse; not attenuated by the error
    of f), from ln v on ln f (a lower bound), the slope of ln f on ln v, and the geometric mean."""
    lv, lf = np.log(d.ref.to_numpy()), np.log(d.cad.to_numpy())
    b_fv = np.polyfit(lv, lf, 1)[0]
    b_vf = np.polyfit(lf, lv, 1)[0]
    return 1 / b_fv, b_vf, b_fv, np.sign(b_fv) * np.sqrt(b_vf / b_fv) if b_fv * b_vf > 0 else np.nan


def _bootstrap(d, group, rng):
    by = {k: g for k, g in d.groupby(group)}
    keys = list(by)
    return len(keys), np.array([exponents(pd.concat([by[k] for k in rng.choice(keys, len(keys))]))
                                for _ in range(BOOTSTRAP)])


def _interval(values, quantile=np.quantile):
    return [float(quantile(values, .025)), float(quantile(values, .975))]


def _variation(d, slope):
    """Spread of lidar speed between pedestrians, pooled and within recording, and the error of single estimates."""
    dev = d.lidar - d.groupby("g").lidar.transform("mean")
    k = d.g.nunique()
    r = np.corrcoef(d.lidar, d.model)[0, 1]
    error = d.model - slope * d.lidar
    return {"sd_pooled": float(d.lidar.std(ddof=1)), "sd_within": float(np.sqrt((dev ** 2).sum() / (len(d) - k))),
            "err_share_r2": float(1 - r ** 2),
            "err_share_ad": float(error.var(ddof=1) / d.model.var(ddof=1)),
            "var_err_r2": float((1 - r ** 2) * d.model.var(ddof=1)), "var_model": float(d.model.var(ddof=1))}


def summarise(tables, calibration, folder):
    """Write the stored lidar results from the detailed tables (tables: function name -> path)."""
    folder = Path(folder)
    with open(tables("lidar/waymo/waymo_diagnostics.pickle"), "rb") as file:
        roles = pickle.load(file)["roles"]
    recs = pd.concat([pd.DataFrame(roles[r]["records"]).assign(split=SPLITS[r]) for r in SPLITS])
    waymo = pd.DataFrame({"rec": recs.source_id, "lidar": recs.waymo_reference_speed_mps.astype(float),
                          "model": recs.algorithm_estimated_speed_mps.astype(float), "split": recs.split}).dropna()
    ids = {"dtype": {"prediction_track_id": str}}
    av2_tracks = av2_population(pd.read_csv(tables("lidar/av2/tracks_window_iou+0.0_r10.csv"), **ids),
                                pd.read_csv(tables("lidar/av2/tracks_full_iou+0.0_r10.csv"), **ids))
    av2 = pd.DataFrame({"rec": av2_tracks.log, "lidar": av2_tracks.ref.astype(float),
                        "model": av2_tracks.est.astype(float), "split": "argoverse2"})
    waymo_sf = pd.read_csv(tables("step_frequency/waymo_tracks.csv"))
    waymo_sf = waymo_sf[valid_step_frequency(waymo_sf)].copy()
    av2_sf = pd.read_csv(tables("lidar/av2_step_frequency.csv"), **ids)
    av2_sf = av2_sf[av2_sf.geometry == "window"].merge(av2_tracks[["log", "prediction_track_id", "ref"]],
                                                       on=["log", "prediction_track_id"])
    av2_sf = av2_sf[valid_step_frequency(av2_sf)].copy()
    pooled = pd.concat([waymo_sf.assign(log="W_" + waymo_sf.source_id)[["log", "ref", "cad"]],
                        av2_sf[["log", "ref", "cad"]]], ignore_index=True)

    n_waymo, boot = _bootstrap(waymo_sf, "source_id", np.random.default_rng(10))
    point = exponents(waymo_sf)
    out = {"recordings": {"waymo": int(waymo.rec.nunique()), "av2": int(av2.rec.nunique())}}
    out["waymo_elasticity"] = {
        "n": len(waymo_sf), "recordings": n_waymo, "spearman": float(stats.spearmanr(waymo_sf.ref, waymo_sf.cad)[0]),
        "pearson_log": float(np.corrcoef(np.log(waymo_sf.ref), np.log(waymo_sf.cad))[0, 1]),
        "eps_reverse": float(point[0]), "eps_reverse_ci": _interval(boot[:, 0], np.nanquantile),
        "slope_lnf_on_lnv": float(point[2]), "slope_lnf_on_lnv_ci": _interval(boot[:, 2]),
        "eps_direct_attenuated": float(point[1]), "eps_direct_ci": _interval(boot[:, 1]),
        "eps_geometric_mean": float(point[3]), "share_boot_slope_fv_le_0": float(np.mean(boot[:, 2] <= 0)),
        "method": "1 / slope of ln(step frequency) on ln(lidar speed), tracks with a valid step frequency; 95 % CI "
                  "from 2,000 bootstrap resamples of recordings"}
    n_pooled, boot = _bootstrap(pooled, "log", np.random.default_rng(20261218))
    point = exponents(pooled)
    alone = exponents(av2_sf)
    out["lidar_elasticity"] = {
        "n": len(pooled), "n_waymo": len(waymo_sf), "n_av2": len(av2_sf), "logs": n_pooled,
        "spearman": float(stats.spearmanr(pooled.ref, pooled.cad)[0]), "eps_reverse": float(point[0]),
        "eps_reverse_ci": _interval(boot[:, 0], np.nanquantile), "slope_lnf_on_lnv": float(point[2]),
        "slope_lnf_on_lnv_ci": _interval(boot[:, 2]), "eps_direct_attenuated": float(point[1]),
        "eps_direct_ci": _interval(boot[:, 1]), "share_boot_slope_fv_le_0": float(np.mean(boot[:, 2] <= 0)),
        "av2_alone_eps_reverse": float(alone[0]), "av2_alone_slope_lnf_on_lnv": float(alone[2]),
        "method": "as waymo_elasticity, with the Waymo and the Argoverse 2 tracks pooled; bootstrap over Waymo "
                  "recordings and Argoverse 2 logs"}

    both = pd.concat([waymo.assign(ds="waymo"), av2.assign(ds="av2")], ignore_index=True)
    both["g"] = both.ds + "|" + both.rec
    slope = calibration["average_derivative"]
    rng = np.random.default_rng(20261229)
    groups = {ds: [g for _, g in both[both.ds == ds].groupby("rec")] for ds in ("waymo", "av2")}
    resampled = []
    for _ in range(BOOTSTRAP):
        parts = [groups[ds][i] for ds in groups for i in rng.integers(0, len(groups[ds]), len(groups[ds]))]
        resampled.append(_variation(pd.concat([p.assign(g=j) for j, p in enumerate(parts)], ignore_index=True), slope))
    resampled = pd.DataFrame(resampled)
    variation = {k: {"value": v, "ci95": [float(resampled[k].quantile(.025)), float(resampled[k].quantile(.975))]}
                 for k, v in _variation(both, slope).items()}
    variation.update(n=int(len(both)), recordings=int(both.groupby(["ds", "rec"]).ngroups),
                     recordings_multi=int((both.groupby(["ds", "rec"]).size() > 1).sum()), bootstrap=BOOTSTRAP)
    out["individual_variation"] = variation

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame({"elasticity": boot[:, 0]}).to_csv(folder / "elasticity_bootstrap.csv", index=False)
    # split of each pedestrian (development: Waymo training recordings, cross-validated estimates; waymo_validation:
    # recordings held out until the model was frozen; argoverse2: never used in a fit) and a recording number (order of
    # first appearance; no identifier of the recording)
    waymo_sf["rec"], av2_sf["rec"] = waymo_sf.source_id, av2_sf.log
    waymo_sf["split"] = waymo_sf.rec.map(dict(zip(waymo.rec, waymo.split)))
    av2_sf["split"] = "argoverse2"
    for name, speed, step in (("waymo", waymo, waymo_sf), ("av2", av2, av2_sf)):
        number = {r: i for i, r in enumerate(pd.unique(pd.concat([speed.rec, step.rec])))}
        speed.assign(recording=speed.rec.map(number))[["lidar", "model", "split", "recording"]].to_csv(
            folder / f"speed_{name}.csv", index=False)
        step.assign(recording=step.rec.map(number))[["ref", "cad", "split", "recording"]].rename(
            columns={"ref": "lidar", "cad": "step_frequency"}).to_csv(folder / f"step_frequency_{name}.csv",
                                                                      index=False)
    return out


def load(src, calibration, check):
    """The stored results as the analysis uses them, with the draws of the elasticity and the random generator in the
    state it has after the Waymo bootstrap."""
    out = src.json("lidar/summary.json")
    pairs = {d: src.csv(f"lidar/speed_{d}.csv", float_precision="round_trip") for d in ("waymo", "av2")}
    for d in ("waymo", "av2"):
        src.path(f"lidar/step_frequency_{d}.csv")
    pairs["pooled"] = pd.concat([pairs["waymo"], pairs["av2"]])
    by, source = calibration["by_dataset"], "results/full_run/lidar/av2_tests.json"
    for d, p in pairs.items():
        check(f"{d}: pedestrians with lidar speed", len(p), by[d]["n_tracks"], 0, source)
        check(f"{d}: average derivative", average_derivative(p.lidar.to_numpy(), p.model.to_numpy()),
              by[d]["average_derivative"], 1e-9, source)
    out["waymo_model"] = {"n": len(pairs["waymo"]), "recordings": out["recordings"]["waymo"],
                          **_agreement(pairs["waymo"]), "sd_lidar": float(pairs["waymo"].lidar.std()),
                          "sd_model": float(pairs["waymo"].model.std())}
    out["av2_model"] = {"n": len(pairs["av2"]), "logs": out["recordings"]["av2"], **_agreement(pairs["av2"])}
    pooled = _agreement(pairs["pooled"])
    out["pooled_model"] = {"n": len(pairs["pooled"]), "r": pooled["r"], "mae": pooled["mae"]}
    check("pooled: correlation with lidar speed", pooled["r"], by["pooled"]["r"], 1e-9, source)
    compared = src.json("lidar/comparison.json")
    check("Argoverse 2: valid step frequencies", out["lidar_elasticity"]["n_av2"],
          compared["av2_window"]["sf"]["v2"]["n_valid"], 0, "results/full_run/lidar/comparison.json")
    check("pooled: Spearman of step frequency and lidar speed", out["lidar_elasticity"]["spearman"],
          compared["pooled_window"]["sf"]["v2"]["rho"], 1e-9, "results/full_run/lidar/comparison.json")
    # the draws of the elasticity follow the Waymo bootstrap in one random stream: repeat that many draws first
    rng = np.random.default_rng(10)
    recordings = out["waymo_elasticity"]["recordings"]
    for _ in range(BOOTSTRAP):
        rng.choice(recordings, recordings)
    boot = src.csv("lidar/elasticity_bootstrap.csv", float_precision="round_trip").elasticity.to_numpy()
    out["elasticity_draws"] = rng.choice(boot[np.isfinite(boot) & (boot > 0)], calibration["draws"])
    out["rng"] = rng
    return out


def _agreement(p):
    return {"r": float(p.lidar.corr(p.model)), "mean_lidar": float(p.lidar.mean()),
            "mean_model": float(p.model.mean()), "mae": float((p.model - p.lidar).abs().mean())}

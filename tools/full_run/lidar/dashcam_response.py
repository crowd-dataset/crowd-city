"""Response of the speed model on the dashcam sample of perturb_dashcam.py (dashcam_perturbed.csv.gz).

Model output = ungated production prediction from the recomputed features (baseline equals speed_P). Summaries:
  E_common  = ln(mean est_{1.05} / mean est_{0.95}) / ln(1.05/0.95)     every pedestrian of the video x f
  E_solo    = same with only the track itself x f (within-video contrast)
  E_common_10 from 0.90 / 1.10; D_add = (mean est_{+0.05} - mean est_{-0.05}) / 0.10 (m/s per m/s, 1.70 m stature)
  locality-weighted versions: mean over localities of the locality elasticity (each locality equal weight)
By class of urban centre population and by quintile of the baseline estimate. Bootstrap over videos (B = 1000).
Writes dashcam_response.json, dashcam_response_by_class.csv, _by_quintile.csv and _by_feature.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
from waymo_calibration import model_predict  # noqa: E402


B, SEED = 1000, 20261216
T = pd.read_csv(INPUTS / "lidar/dashcam_perturbed.csv.gz", dtype={"track": str})
X = T[[f"f{i}" for i in range(12)]].to_numpy(float)
ok = np.isfinite(X).all(1)
T["m"] = np.nan
T.loc[ok, "m"] = model_predict(X[ok])
T["k"] = T.kind + "_" + T.value.map(lambda v: f"{v:g}")
W = T.pivot_table(index=["segment", "track"], columns="k", values="m").add_prefix("e_").reset_index()
b0 = T[T.kind == "none"].set_index(["segment", "track"])
W = W.join(b0[["speed_P", "status"]], on=["segment", "track"])
W["video"] = W.segment.str.rsplit("_", n=2).str[0]
S = pd.read_csv(INPUTS / "lidar/dashcam_sample.csv.gz")
W = W.merge(S[["segment", "locality_id"]], on="segment")
L = pd.read_csv(INPUTS / "city_size/localities_P_speed_name_rate.csv")
edges = [0, 1e5, 3e5, 1e6, 3e6, 1e7, 1e12]
labs = ["<0.1 M", "0.1-0.3 M", "0.3-1 M", "1-3 M", "3-10 M", ">10 M"]
L["cls"] = pd.cut(L.ucdb_pop, edges, labels=labs, right=False).astype(str)
W = W.merge(L[["loc", "cls"]].rename(columns={"loc": "locality_id"}), on="locality_id", how="left")
rep = {"tracks": int(len(W)), "segments": int(W.segment.nunique()), "videos": int(W.video.nunique()),
       "localities": int(W.locality_id.nunique()),
       "baseline_vs_speed_P_max_abs": float((W.e_none_1 - W.speed_P).abs().max()),
       "baseline_exact_share": float(((W.e_none_1 - W.speed_P).abs() < 1e-6).mean()),
       "missing_any_perturbation": int(W.filter(like="e_").isna().any(axis=1).sum())}
W = W.dropna(subset=[c for c in W.columns if c.startswith("e_")])
W["q"] = pd.qcut(W.e_none_1, 5, labels=False) + 1


def el(a, b, fa, fb):
    return float(np.log(a / b) / np.log(fa / fb))


def summ(d):
    o = {"n": len(d)}
    o["E_common"] = el(d["e_mult_1.05"].mean(), d["e_mult_0.95"].mean(), 1.05, 0.95)
    o["E_common_10"] = el(d["e_mult_1.1"].mean(), d["e_mult_0.9"].mean(), 1.10, 0.90)
    o["E_solo"] = el(d["e_solo_1.05"].mean(), d["e_solo_0.95"].mean(), 1.05, 0.95)
    o["ratio_common_over_solo"] = o["E_common"] / o["E_solo"]
    o["D_add_0.05"] = float((d["e_add_0.05"].mean() - d["e_add_-0.05"].mean()) / 0.10)
    o["D_add_0.10"] = float((d["e_add_0.1"].mean() - d["e_add_-0.1"].mean()) / 0.20)
    for f in (0.90, 0.95, 1.05, 1.10):
        o[f"E_common_{f:g}"] = el(d[f"e_mult_{f:g}"].mean(), d["e_none_1"].mean(), f, 1.0)
    g = d.groupby("locality_id")[["e_mult_1.05", "e_mult_0.95", "e_solo_1.05", "e_solo_0.95"]].mean()
    o["E_common_locality_weighted"] = float(np.mean(np.log(g["e_mult_1.05"] / g["e_mult_0.95"]) / np.log(1.05 / 0.95)))
    o["E_solo_locality_weighted"] = float(np.mean(np.log(g["e_solo_1.05"] / g["e_solo_0.95"]) / np.log(1.05 / 0.95)))
    o["mean_est"] = float(d.e_none_1.mean())
    return o


def boot(d, rng, b=B):
    vids = d.video.unique()
    idx = {v: i for v, i in d.groupby("video").indices.items()}
    out = []
    for _ in range(b):
        s = np.concatenate([idx[v] for v in rng.choice(vids, len(vids))])
        out.append(summ(d.iloc[s]))
    o = pd.DataFrame(out)
    return {k: [float(o[k].quantile(.025)), float(o[k].quantile(.975))] for k in o if k != "n"}


rng = np.random.default_rng(SEED)
rep["all"] = {"point": summ(W), "ci95": boot(W, rng)}
rows = []
for name, col, levels in (("class", "cls", labs), ("quintile", "q", [1, 2, 3, 4, 5])):
    for lv in levels:
        d = W[W[col] == lv]
        if len(d) < 50:
            rows.append({"by": name, "level": lv, "n": len(d)})
            continue
        p, c = summ(d), boot(d, rng, 400)
        rows.append({"by": name, "level": lv, "localities": int(d.locality_id.nunique()), **p,
                     **{f"{k}_lo": v[0] for k, v in c.items()}, **{f"{k}_hi": v[1] for k, v in c.items()}})
Tb = pd.DataFrame(rows)
Tb[Tb.by == "class"].to_csv(remade("lidar/dashcam_response_by_class.csv"), index=False, float_format="%.4g")
Tb[Tb.by == "quintile"].to_csv(remade("lidar/dashcam_response_by_quintile.csv"), index=False, float_format="%.4g")
# status changes under perturbation (gates): share of baseline-valid tracks rejected at x0.90 / x1.10
st = T[T.kind == "mult"].groupby("value").status.apply(lambda s: float((s != "valid").mean()))
rep["share_rejected_by_gates_under_mult"] = {f"{k:g}": v for k, v in st.items()}
rep["no_class"] = int(W.cls.isna().sum() + (W.cls == "nan").sum())
json.dump(rep, open(remade("lidar/dashcam_response.json"), "w"), indent=1, default=float)
p, c = rep["all"]["point"], rep["all"]["ci95"]
print({k: v for k, v in rep.items() if k != "all"})
for k in p:
    print(f"{k:32s} {p[k]:.4f} {np.round(c.get(k, [np.nan, np.nan]), 4)}")
print(Tb.reindex(columns=["by", "level", "n", "E_common", "E_common_lo", "E_common_hi", "E_solo",
                          "ratio_common_over_solo", "D_add_0.05", "mean_est"]).to_string())

# response of each model input: x1.05 common vs solo
FN = ["compensated_robust_speed_proxy_mps", "raw_speed_proxy_mps", "q_speed_proxy_mps", "robust_speed_proxy_mps",
      "source_relative_log_raw_proxy", "source_relative_log_q_proxy", "source_relative_log_robust_proxy",
      "source_relative_log_compensated_robust_proxy", "source_compensated_robust_percentile", "q_fit_r2",
      "duration_seconds", "height_ratio"]
idx = ["segment", "track"]
base = T[T.kind == "none"].set_index(idx)[[f"f{i}" for i in range(12)]]
fr = []
for kind, val in (("mult", 1.05), ("solo", 1.05), ("add", 0.05)):
    P = T[(T.kind == kind) & np.isclose(T.value, val)].set_index(idx)[[f"f{i}" for i in range(12)]].reindex(base.index)
    for i, f in enumerate(FN):
        d = P[f"f{i}"] - base[f"f{i}"]
        r = {"perturbation": f"{kind}_{val:g}", "input": f, "mean_change": d.mean(),
             "median_abs_change": d.abs().median(), "share_changed": float((d.abs() > 1e-9).mean())}
        if i < 4:
            pos = (base[f"f{i}"] > 0) & (P[f"f{i}"] > 0)
            r["median_elasticity"] = float(np.median(np.log(P[f"f{i}"][pos] / base[f"f{i}"][pos]) / np.log(1.05)))
        fr.append(r)
pd.DataFrame(fr).to_csv(remade("lidar/dashcam_response_by_feature.csv"), index=False, float_format="%.4g")
print(pd.DataFrame(fr).to_string())

"""The main results: calibration, elasticity, city-size rows, controls, wealth and agreement of the measures.

Run after calibration.py. Writes output/results_main.json (all quantities), output/data/*.csv (data of the figures) and
output/reproduction.csv (each key number of the stored tables against this script; a mismatch is listed, not hidden).

Definitions:
- Measures: crossing speed (set P, drive limit 4.5 h), step frequency v2 of crossers and of footpath pedestrians.
  Localities with >= 50 tracks of the measure (the primary threshold of city_size_analysis.py).
- Rows of the main table: pooled GHSL (R1), pooled mapping (R6), within country GHSL (R5), within country mapping (A1),
  with log10 GDP per head (PPP) as a covariate, GHSL and mapping. OLS on locality means, CI clustered by country.
- % per tenfold = 100 b / mean of the row's locality means (speed: b / AD, "real units").
- Scaling exponent beta = slope of log10 measure on log10 population. Step frequency: OLS of log10 locality mean.
  Speed: OLS of log10 of the calibrated locality mean v_bar + (m - v_bar) / AD (the estimate rescaled about the sample
  mean by the calibration's average derivative); CI from draws of the linearised exponent b / (AD v_bar ln 10) with b
  normal and AD log-normal (calibration.json).
- Classic relation: v = 0.86 log10 P + 0.05 ft/s (Bornstein and Bornstein 1976, caption of Fig. 1, read in the
  original), 0.262 m/s per tenfold; its exponent at our mean speed = 0.262 / (v_bar ln 10). Bettencourt et al. 2007
  (PNAS 104:7301) fit 0.09 +- 0.02 to the same data (second reference).
- Share of the classic relation = exponent in speed terms / classic exponent at our mean speed (for speed this is
  b / AD / 0.262). Step frequency in speed terms: exponent x elasticity of speed w.r.t. step frequency,
  reported for the lidar elasticity and for the literature value (Collins and Kuo 2013), never one silently.
calibration = Waymo + Argoverse 2 pooled (calibration.json); real-unit numbers of the speed rows also with
the Waymo-only and Argoverse-2-only AD (sensitivity; Argoverse 2 point only); lidar elasticity = Waymo + Argoverse 2
pooled (same method as Waymo's, which is kept as waymo_elasticity); Argoverse 2 facts in res["av2"].
"""
import json
import pickle

import numpy as np
import pandas as pd
from scipy import stats

import shared as C
from shared import NS, load_measure, ols_cluster
from paths import INPUTS

import av2_tests as AV2T  # upstream/lidar: population(), ad_binned()

RNG = np.random.default_rng(10)
OUT = C.BUILD
(OUT / "data").mkdir(exist_ok=True)
LN10 = np.log(10)
CLASSIC = 0.86 * C.FT
AD, (AD_LO, AD_HI) = C.AD, C.CAL["ci95"]
ADD = np.exp(np.random.default_rng(20261215).normal(C.CAL["lognormal_mu"], C.CAL["lognormal_sigma"], C.CAL["draws"]))
ND = C.CAL["draws"]
# sensitivity of the real-unit numbers to the calibration dataset : Waymo alone (draws as the primary),
# Argoverse 2 alone (CI reaches zero: point value only). Own RNG, so the primary numbers' draws are unchanged.
CAL_ALT = {}
for _k in ("waymo", "av2"):
    _c = C.CAL["by_dataset"][_k]
    CAL_ALT[_k] = {"ad": _c["average_derivative"],
                   "draws": None if _c["lognormal_mu"] is None else
                   np.exp(np.random.default_rng(20261216).normal(_c["lognormal_mu"], _c["lognormal_sigma"], ND))}
RNG_SENS = np.random.default_rng(20261217)
# differences BETWEEN localities (or videos) in crossing speed are divided by the common-shift constant
# (calibration.json "common_shift", pooled AD x common/solo response ratio); contrasts WITHIN a video keep AD. The
# between draws use the same standard normals as ADD (same seed), so the two constants' draws are comonotone.
KB, (KB_LO, KB_HI) = C.KAPPA, C.CS["ci95"]
KBD = C.const_draws("between", 20261215)
WS, WSD = C.WS, C.const_draws("within", 20261215)   # within-segment constant (dashcam), same standard normals
CONV = {"between": (KB, KBD), "within": (WS, WSD)}
# calibration sensitivity of the share of the classic relation: constant point value and draws
# (None = CI reaches zero: the constant fixed at its point value, the slope's sampling interval carried)
_cs = C.CS


def _ln(e, seed):
    return np.exp(np.random.default_rng(seed).normal(e["lognormal_mu"], e["lognormal_sigma"], ND))


# columns in the table's order: primary (dashcam transfer), lidar ratio only, dashcam
# response alone, road-rule AD x E_common_X / E_solo_L, Waymo alone, Argoverse 2 alone (point only), no correction
# (AD_L).
# The lidar "direct" derivative keeps its macro (numbers_main.py) but is no longer a column.
_alt = _cs["alternatives"]
SENS = {"primary": (KB, KBD),
        "lidarratio": (_alt["lidar_ratio"]["value"], _ln(_alt["lidar_ratio"], 20261221)),
        "dashcam": (_alt["dashcam"]["value"], _ln(_alt["dashcam"], 20261222)),
        "roadrule": (_alt["roadrule"]["value"], _ln(_alt["roadrule"], 20261223)),
        "waymo": (_alt["waymo"]["value"], _ln(_alt["waymo"], 20261224)),
        "av2": (_alt["av2"]["value"], None),
        "nocorr": (AD, ADD)}
assert _alt["av2"]["lognormal_mu"] is None      # point only
RNG_SENS2 = np.random.default_rng(20261225)
res = {"calibration": C.CAL}
repro = []


def check(name, build, reported, tol, source):
    ok = bool(np.isclose(build, reported, rtol=0, atol=tol))
    repro.append({"quantity": name, "build": build, "reported": reported, "abs_diff": abs(build - reported),
                  "tol": tol, "ok": ok, "source": source})


# ============================================================================== literature constants (verified
# sources)
LIT = {
    "classic_fts_per_tenfold": 0.86, "classic_intercept_fts": 0.05, "classic_r": 0.91, "classic_places": 15,
    "classic_r2": 0.82, "classic_walkers": 309,
    "classic_source": "Bornstein & Bornstein 1976, doi 10.1038/259557a0: V = 0.86 log P + 0.05 and r2 = 0.82 in the "
                      "caption of Fig. 1 (velocity over 50 ft, axis in feet per second), r = 0.91 and N = 309 in the "
                      "text; read in the original",
    "bettencourt_beta": 0.09, "bettencourt_pm": 0.02, "bettencourt_r2": 0.80,
    "bettencourt_source": "Bettencourt et al. 2007 PNAS 104:7301-7306, doi 10.1073/pnas.0610172104 (text, Fig. 2a; "
                          "read at PMC1852329)",
    # step length l ~ v^beta  =>  f = v / l ~ v^(1 - beta)  =>  elasticity of v w.r.t. f = 1 / (1 - beta)
    "collins_kuo_beta": 0.54, "collins_kuo_beta_sd": 0.10, "collins_kuo_n": 14,
    "collins_kuo_source": "Collins & Kuo 2013 PLoS ONE 8:e73597 (s = alpha v^beta, beta 0.54 +- 0.10 s.d., 14 adults, "
                          "over-ground)",
    "wu_beta": 0.577, "wu_beta_ci": 0.061, "wu_range": [0.45, 0.73],
    "wu_source": "Wu et al. 2019 Sci Rep 9:18079 (own fit 0.577 +- 0.061 at 0.1-0.6 m/s, 8 adults; literature range "
                 "0.45-0.73 for 0.5 to >2.0 m/s citing Grieve & Gear 1966 and Collins & Kuo 2013)",
}
LIT["eps_lit"] = 1 / (1 - LIT["collins_kuo_beta"])
LIT["eps_lit_sd_range"] = [1 / (1 - (LIT["collins_kuo_beta"] - .10)), 1 / (1 - (LIT["collins_kuo_beta"] + .10))]
LIT["eps_wu_range"] = [1 / (1 - b) for b in LIT["wu_range"]]
LIT["eps_wu_own"] = 1 / (1 - LIT["wu_beta"])
res["literature"] = LIT

# ============================================================================== Waymo: model and step frequency
diag = pickle.load(open(INPUTS / "lidar/waymo/waymo_diagnostics.pickle", "rb"))
recs = pd.concat([pd.DataFrame(diag["roles"][r]["records"]).assign(role=r)
                  for r in ("training_cross_validation", "untouched_validation_test")])
WM = pd.DataFrame({"source_id": recs.source_id, "role": recs.role,
                   "lidar": recs.waymo_reference_speed_mps.astype(float),
                   "model": recs.algorithm_estimated_speed_mps.astype(float)}).dropna()
WM.to_csv(OUT / "data" / "waymo_model.csv", index=False)
check("Waymo out-of-sample tracks", len(WM), C.CAL["n_tracks_waymo"], 0, "inputs/lidar/waymo_calibration.json")
res["waymo_model"] = {"n": len(WM), "recordings": int(WM.source_id.nunique()), "r": float(WM.lidar.corr(WM.model)),
                      "mean_lidar": float(WM.lidar.mean()), "mean_model": float(WM.model.mean()),
                      "sd_lidar": float(WM.lidar.std()), "sd_model": float(WM.model.std()),
                      "mae": float((WM.model - WM.lidar).abs().mean())}

# ============================================================================== Argoverse 2 : model and pooled
_full = pd.read_csv(INPUTS / "lidar/av2/tracks_full_iou+0.0_r10.csv", dtype={"prediction_track_id": str})
AP = AV2T.population(pd.read_csv(INPUTS / "lidar/av2/tracks_window_iou+0.0_r10.csv",
                                 dtype={"prediction_track_id": str}), _full)
AM = pd.DataFrame({"log": AP.log, "prediction_track_id": AP.prediction_track_id, "city": AP.city,
                   "lidar": AP.ref.astype(float), "model": AP.est.astype(float)})
AM.to_csv(OUT / "data" / "av2_model.csv", index=False)
check("AV2 primary population", len(AM), C.CAL["n_tracks_av2"], 0, "inputs/lidar/av2_tests.json")
check("AV2 AD (binned)", AV2T.ad_binned(AM.lidar.to_numpy(), AM.model.to_numpy()),
      C.CAL["by_dataset"]["av2"]["average_derivative"], 1e-9, "inputs/lidar/av2_tests.json")
PM = pd.concat([WM[["lidar", "model"]], AM[["lidar", "model"]]])
check("pooled AD (binned)", AV2T.ad_binned(PM.lidar.to_numpy(), PM.model.to_numpy()), AD, 1e-9,
      "inputs/lidar/av2_tests.json pooled")
check("pooled r model vs lidar", float(PM.lidar.corr(PM.model)), C.CAL["by_dataset"]["pooled"]["r"], 1e-9,
      "inputs/lidar/av2_tests.json pooled")
res["av2_model"] = {"n": len(AM), "logs": int(AM.log.nunique()), "r": float(AM.lidar.corr(AM.model)),
                    "mean_lidar": float(AM.lidar.mean()), "mean_model": float(AM.model.mean()),
                    "mae": float((AM.model - AM.lidar).abs().mean())}
res["pooled_model"] = {"n": len(PM), "r": float(PM.lidar.corr(PM.model)),
                       "mae": float((PM.model - PM.lidar).abs().mean())}


def v2mask(W):
    """Step frequency v2 validity (q 20.58, edge margin 0.10 Hz, dominance 1, 3 s, height 0.08)."""
    raw = np.round(W.peak_raw.fillna(-9) * 100)
    dom = np.where(W.p2.notna() & (W.p2 > 0), W.p1 / W.p2.where(W.p2 > 0, 1), np.inf)
    return W.cad.notna() & (W.q >= 20.58) & (raw >= 140) & (raw <= 260) & (dom >= 1.0) & (W.dur >= 3.0) & (W.med_h >=
                                                                                                           0.08)


W = pd.read_csv(INPUTS / "step_frequency/waymo_tracks.csv")
WV = W[v2mask(W)].copy()
WV.to_csv(OUT / "data" / "waymo_sf_v2.csv", index=False)
rho = float(stats.spearmanr(WV.ref, WV.cad)[0])
check("Waymo v2 valid tracks", len(WV), 121, 0, "recorded when the definition was chosen")
check("Waymo v2 Spearman", rho, 0.518, 0.0006, "recorded when the definition was chosen")


def elast(d):
    lv, lf = np.log(d.ref.to_numpy()), np.log(d.cad.to_numpy())
    b_fv = np.polyfit(lv, lf, 1)[0]            # ln f on ln v: not attenuated by error in f
    b_vf = np.polyfit(lf, lv, 1)[0]            # ln v on ln f: attenuated by error in f (lower bound)
    return 1 / b_fv, b_vf, b_fv, np.sign(b_fv) * np.sqrt(b_vf / b_fv) if b_fv * b_vf > 0 else np.nan


e_pt = elast(WV)
by = {k: g for k, g in WV.groupby("source_id")}
keys = list(by)
bs = []
for _ in range(2000):
    s = pd.concat([by[k] for k in RNG.choice(keys, len(keys))])
    bs.append(elast(s))
bs = np.array(bs)
inv = bs[:, 0]
res["waymo_elasticity"] = {"n": len(WV), "recordings": len(keys), "spearman": rho,
                           "pearson_log": float(np.corrcoef(np.log(WV.ref), np.log(WV.cad))[0, 1]),
                           "eps_reverse": float(e_pt[0]), "eps_reverse_ci": [float(np.nanquantile(inv, .025)),
                                                                             float(np.nanquantile(inv, .975))],
                           "slope_lnf_on_lnv": float(e_pt[2]),
                           "slope_lnf_on_lnv_ci": [float(np.quantile(bs[:, 2], .025)),
                                                   float(np.quantile(bs[:, 2], .975))],
                           "eps_direct_attenuated": float(e_pt[1]),
                           "eps_direct_ci": [float(np.quantile(bs[:, 1], .025)), float(np.quantile(bs[:, 1], .975))],
                           "eps_geometric_mean": float(e_pt[3]),
                           "share_boot_slope_fv_le_0": float(np.mean(bs[:, 2] <= 0)),
                           "method": "eps = 1 / slope of ln(step frequency v2) on ln(lidar speed), valid "
                           "v2 tracks; 95 " "% CI from 2,000 recording-bootstrap resamples (percentile of 1/slope); "
                           "ln v on ln f " "(attenuated by the error in step frequency) is a lower bound"}
EPS_W = float(e_pt[0])

# pooled Waymo + Argoverse 2 : same method; AV2 = primary window population, step frequency recomputed from
# the box files (av2_step_frequency.csv, as comparison.py), v2 validity as above; bootstrap over logs and recordings.
SA = pd.read_csv(INPUTS / "lidar/av2_step_frequency.csv", dtype={"prediction_track_id": str})
SA = SA[SA.geometry == "window"].merge(AP[["log", "prediction_track_id", "ref"]], on=["log", "prediction_track_id"])
AV = SA[v2mask(SA)].copy()
AV.to_csv(OUT / "data" / "av2_sf_v2.csv", index=False)
PV = pd.concat([WV.assign(log="W_" + WV.source_id)[["log", "ref", "cad"]], AV[["log", "ref", "cad"]]],
               ignore_index=True)
bcmp = json.load(open(INPUTS / "lidar/comparison.json"))
check("AV2 v2 valid tracks (window)", len(AV), bcmp["av2_window"]["sf"]["v2"]["n_valid"], 0,
      "inputs/lidar/comparison.json")
check("pooled v2 valid tracks", len(PV), bcmp["pooled_window"]["sf"]["v2"]["n_valid"], 0,
      "inputs/lidar/comparison.json")
check("pooled v2 Spearman", float(stats.spearmanr(PV.ref, PV.cad)[0]), bcmp["pooled_window"]["sf"]["v2"]["rho"], 1e-9,
      "inputs/lidar/comparison.json")
p_pt = elast(PV)
byp = {k: g for k, g in PV.groupby("log")}
keysp = list(byp)
rng_p = np.random.default_rng(20261218)
bsp = np.array([elast(pd.concat([byp[k] for k in rng_p.choice(keysp, len(keysp))])) for _ in range(2000)])
invp = bsp[:, 0]
res["lidar_elasticity"] = {"n": len(PV), "n_waymo": len(WV), "n_av2": len(AV), "logs": len(keysp),
                           "spearman": float(stats.spearmanr(PV.ref, PV.cad)[0]), "eps_reverse": float(p_pt[0]),
                           "eps_reverse_ci": [float(np.nanquantile(invp, .025)), float(np.nanquantile(invp, .975))],
                           "slope_lnf_on_lnv": float(p_pt[2]),
                           "slope_lnf_on_lnv_ci": [float(np.quantile(bsp[:, 2], .025)),
                                                   float(np.quantile(bsp[:, 2], .975))],
                           "eps_direct_attenuated": float(p_pt[1]),
                           "eps_direct_ci": [float(np.quantile(bsp[:, 1], .025)), float(np.quantile(bsp[:, 1], .975))],
                           "share_boot_slope_fv_le_0": float(np.mean(bsp[:, 2] <= 0)),
                           "av2_alone_eps_reverse": float(elast(AV)[0]),
                           "av2_alone_slope_lnf_on_lnv": float(elast(AV)[2]),
                           "method": "as waymo_elasticity, Waymo v2-valid tracks and Argoverse 2 primary-window "
                           "v2-valid tracks pooled; bootstrap over Waymo recordings and Argoverse 2 logs (2,000, "
                           "seed 20261218)"}
EPS_W = float(p_pt[0])                         # the lidar-based elasticity used (pooled)
EPS_W_DRAWS = RNG.choice(invp[np.isfinite(invp) & (invp > 0)], ND)
np.save(OUT / "data" / "eps_lidar_draws.npy", EPS_W_DRAWS)     # robustness_results.py: shares of the robustness rows
EPS_L = LIT["eps_lit"]


# ============================================================================== per measure
def lin_exponent_speed(b, se, vbar, real=True):
    d = RNG.normal(b, se, ND) / (KBD if real else 1) / (vbar * LN10)
    return d


def exponent_direct(L, x, covs=(), fe=False, speed=False):
    d = L.dropna(subset=["mean", x, *covs]).copy()
    vbar = d["mean"].mean()
    d["mean"] = np.log10(vbar + (d["mean"] - vbar) / KB) if speed else np.log10(d["mean"])
    Xm = d[[x, *covs]].to_numpy(float)
    if fe:
        Xm = np.column_stack([Xm, pd.get_dummies(d.iso3, drop_first=True, dtype=float).to_numpy()])
    b, se, _ = ols_cluster(d["mean"].to_numpy(), Xm, d.iso3)
    return float(b[1]), float(se[1])


SPECS = [("pooled_ghsl", "Pooled, GHSL", "lpop_ghsl", (), False),
         ("pooled_map", "Pooled, mapping", "lpop_map", (), False),
         ("within_ghsl", "Within country, GHSL", "lpop_ghsl", (), True),
         ("within_map", "Within country, mapping", "lpop_map", (), True),
         ("gdp_ghsl", "With GDP per head, GHSL", "lpop_ghsl", ("lppp",), False),
         ("gdp_map", "With GDP per head, mapping", "lpop_map", ("lppp",), False)]
STORED = {"P_speed": C.SP["rows"], "sf_v2_crossers": INPUTS / "city_size/rows_sf_v2_crossers.csv",
          "sf_v2_footpath": INPUTS / "city_size/rows_sf_v2_footpath.csv"}
STORED_ROW = {"pooled_ghsl": "R1 primary: GHSL, >= 50, OLS clustered",
              "pooled_map": "R6 mapping population (own sample)",
              "within_ghsl": "R5 within country (country fixed effects)",
              "within_map": "A1 within country, mapping population (after plan)"}
TAB = []
classic_beta = None
for M in C.MEASURES:
    speed = M == "P_speed"
    C.set_globals(real=speed)
    X = load_measure(M)
    L50 = NS["loc_table"](X, 50)
    S1 = L50.dropna(subset=["lpop_ghsl"])
    st = pd.read_csv(STORED[M])
    mres = {"tracks_after_drive_limit": int(len(X)), "localities_all": int(X["loc"].nunique()),
            "countries_all": int(X.iso3.nunique()), "localities_50": int(len(L50)),
            "countries_50": int(L50.iso3.nunique()), "tracks_in_50": int(L50.n.sum()),
            "localities_ghsl": int(len(S1)), "countries_ghsl": int(S1.iso3.nunique()),
            "mean_of_means": float(L50["mean"].mean()), "sd_of_means": float(L50["mean"].std()),
            "track_mean": float(X.y.mean()), "track_sd": float(X.y.std()),
            "videos": int(X.video.nunique()), "pop_range_ghsl": [float(S1.ucdb_pop.min()), float(S1.ucdb_pop.max())],
            "pop_median_ghsl": float(S1.ucdb_pop.median())}
    if speed:
        mres["real_sd_of_means"] = mres["sd_of_means"] / KB
        classic_beta = CLASSIC / (float(S1["mean"].mean()) * LN10)
        res["classic_beta_at_mean"] = classic_beta
        res["classic_pct_per_tenfold_at_mean"] = 100 * CLASSIC / float(S1["mean"].mean())
        res["classic_bornstein_local_beta_at_median_pop"] = 0.86 / ((0.86 * np.log10(mres["pop_median_ghsl"]) + 0.05) *
                                                                    LN10)
    # ---- rows
    rows = {}
    for key, lab, x, covs, fe in SPECS:
        L = L50.dropna(subset=["lppp"]) if covs else L50
        r = NS["row"](lab, L, x, covs=covs, fe=fe)
        vbar = L.dropna(subset=["mean", x, *covs])["mean"].mean()
        r["mean"] = vbar
        r["pct"], r["pct_lo"], r["pct_hi"] = (100 * r[k] / vbar for k in ("slope", "lo", "hi"))
        bd, sd_ = exponent_direct(L, x, covs, fe, speed)
        if speed:
            dr = lin_exponent_speed(r["slope"], r["se"], vbar)
            r["beta"] = bd
            r["beta_lin"] = r["slope"] / KB / (vbar * LN10)
            r["beta_lo"], r["beta_hi"], r["beta_up95"] = (float(np.quantile(dr, q)) for q in (.025, .975, .95))
            r["real_pct"] = 100 * r["slope"] / KB / vbar
            rd = 100 * RNG.normal(r["slope"], r["se"], ND) / KBD / vbar
            r["real_pct_lo"], r["real_pct_hi"] = (float(np.quantile(rd, q)) for q in (.025, .975))
            r["real_slope"] = r["slope"] / KB
            r["real_slope_lo"], r["real_slope_hi"] = r["real_pct_lo"] * vbar / 100, r["real_pct_hi"] * vbar / 100
            sh = dr / classic_beta
            r["share"] = r["beta_lin"] / classic_beta
            r["share_lo"], r["share_hi"], r["share_up95"] = (float(np.quantile(sh, q)) for q in (.025, .975, .95))
            r["share_bettencourt"] = r["beta_lin"] / LIT["bettencourt_beta"]
            r["mde80_real"] = 2.80 * r["se"] / KB
            r["mde80_share"] = 2.80 * r["se"] / KB / CLASSIC
            for sk, (a_, dd_) in SENS.items():      # calibration sensitivity of the share
                r[f"sens_{sk}_k"] = a_
                r[f"sens_{sk}_share"] = r["slope"] / a_ / (vbar * LN10) / classic_beta
                if dd_ is not None:
                    sh_ = RNG_SENS2.normal(r["slope"], r["se"], ND) / dd_ / (vbar * LN10) / classic_beta
                    r[f"sens_{sk}_share_lo"], r[f"sens_{sk}_share_hi"] = (float(np.quantile(sh_, q)) for q in (.025,
                                                                                                               .975))
                else:
                    r[f"sens_{sk}_share_lo"], r[f"sens_{sk}_share_hi"] = \
                        ((r["slope"] + z_ * r["se"]) / a_ / (vbar * LN10) / classic_beta for z_ in (-1.96, 1.96))
            r["sens_primary_share_lo"], r["sens_primary_share_hi"] = r["share_lo"], r["share_hi"]   # = main table
            for ck, ca in CAL_ALT.items():          # calibration-dataset sensitivity
                a_ = ca["ad"]
                r[f"real_pct_{ck}"] = 100 * r["slope"] / a_ / vbar
                r[f"beta_{ck}"] = r["slope"] / a_ / (vbar * LN10)
                r[f"share_{ck}"] = r[f"beta_{ck}"] / classic_beta
                if ca["draws"] is not None:
                    bd_ = RNG_SENS.normal(r["slope"], r["se"], ND)
                    rd_ = 100 * bd_ / ca["draws"] / vbar
                    dr_ = bd_ / ca["draws"] / (vbar * LN10)
                    r[f"real_pct_{ck}_lo"], r[f"real_pct_{ck}_hi"] = (float(np.quantile(rd_, q)) for q in (.025, .975))
                    r[f"beta_{ck}_lo"], r[f"beta_{ck}_hi"] = (float(np.quantile(dr_, q)) for q in (.025, .975))
                    r[f"share_{ck}_lo"], r[f"share_{ck}_hi"], r[f"share_{ck}_up95"] = \
                        (float(np.quantile(dr_ / classic_beta, q)) for q in (.025, .975, .95))
                else:   # AD fixed at its point value, the slope's sampling interval carried
                    for q_, z_ in (("lo", -1.96), ("hi", 1.96), ("up95", 1.645)):
                        b_ = r["slope"] + z_ * r["se"]
                        if q_ != "up95":
                            r[f"real_pct_{ck}_{q_}"] = 100 * b_ / a_ / vbar
                            r[f"beta_{ck}_{q_}"] = b_ / a_ / (vbar * LN10)
                        r[f"share_{ck}_{q_}"] = b_ / a_ / (vbar * LN10) / classic_beta
        else:
            r["beta"], r["beta_se"] = bd, sd_
            r["beta_lin"] = r["slope"] / (vbar * LN10)
            r["beta_lo"], r["beta_hi"] = bd - 1.96 * sd_, bd + 1.96 * sd_
            bdraw = RNG.normal(bd, sd_, ND)
            for tag, eps, edraw in (("lit", EPS_L, EPS_L), ("lidar", EPS_W, EPS_W_DRAWS)):
                sh = bdraw * edraw / classic_beta
                r[f"speed_beta_{tag}"] = bd * eps
                r[f"speed_pct_{tag}"] = 100 * (10 ** (bd * eps) - 1)
                r[f"share_{tag}"] = bd * eps / classic_beta
                r[f"share_{tag}_lo"], r[f"share_{tag}_hi"], r[f"share_{tag}_up95"] = (float(np.quantile(sh, q))
                                                                                      for q in (.025, .975, .95))
        rows[key] = r
        if key in STORED_ROW:
            s = st[st.row == STORED_ROW[key]].iloc[0]
            for k, tol in (("slope", 5e-6), ("lo", 5e-6), ("hi", 5e-6), ("n_localities", 0), ("n_countries", 0)):
                check(f"{M} {key} {k}", float(r[k]), float(s[k]), tol, C.label(STORED[M]))
            if speed:
                # the stored real slope is slope / 0.52 (Waymo AD, rounded). The primary AD is the pooled
                # Waymo + Argoverse 2 value, so the stored value is rescaled by 0.52 / AD before comparing.
                check(f"{M} {key} real slope (stored x 0.52 / {AD:.4f})", r["slope"] / AD, float(s["real"]) * 0.52 /
                      AD, 2e-4, C.label(STORED[M]))
                # the real slope between localities uses the common-shift constant; checked against the
                # stored value rescaled to it (0.52 / constant)
                check(f"{M} {key} real slope, common-shift constant (stored x 0.52 / {KB:.4f})", r["real_slope"],
                      float(s["real"]) * 0.52 / KB, 2e-4, C.label(STORED[M]))
    mres["rows"] = rows
    # other rows for the text: thresholds, density, suburbs, R2 mixed (variance components)
    extra = {"thr30": NS["row"]("R3", NS["loc_table"](X, 30), "lpop_ghsl"),
             "thr100": NS["row"]("R4", NS["loc_table"](X, 100), "lpop_ghsl"),
             "density": NS["row"]("R7", L50, "ldens_ghsl"),
             "no_suburbs": NS["row"]("R8", L50[~L50.suburb.astype(bool)], "lpop_ghsl")}
    for k, v in extra.items():
        v["pct"] = 100 * v["slope"] / L50["mean"].mean()
    Tm = X[X["loc"].isin(S1.index)].assign(xg=lambda d: d["loc"].map(S1.lpop_ghsl))
    b2, se2, mm = NS["mixed"](Tm, "xg")
    s2 = st[st.row.str.startswith("R2")].iloc[0]
    check(f"{M} R2 mixed slope", b2, float(s2.slope), 2e-5, C.label(STORED[M]))
    stored_vc = json.loads(s2.note)
    for k in ("var_track", "var_video", "var_locality", "var_country"):
        check(f"{M} R2 {k}", mm[k], stored_vc[k], max(2e-6, 1e-3 * stored_vc[k]), C.label(STORED[M]))
    extra["mixed"] = {"slope": b2, "se": se2, "pct": 100 * b2 / S1["mean"].mean(), **mm,
                      "n_tracks": int(len(Tm))}
    tot = sum(mm[k] for k in ("var_track", "var_video", "var_locality", "var_country"))
    extra["variance_shares"] = {k.replace("var_", ""): mm[k] / tot for k in ("var_track", "var_video", "var_locality",
                                                                             "var_country")}
    extra["variance_total"] = tot
    mres["extra"] = extra
    # ---- six classes (as city_size_analysis.py)
    edges = [0, 1e5, 3e5, 1e6, 3e6, 1e7, 1e12]
    labs = ["<0.1 M", "0.1-0.3 M", "0.3-1 M", "1-3 M", "3-10 M", ">10 M"]
    S1c = S1.assign(cls=pd.cut(S1.ucdb_pop, edges, labels=labs, right=False))
    cls = []
    for lab in labs:
        k = S1c.cls == lab
        yy = S1c["mean"][k].to_numpy()
        g = S1c.iso3[k]
        if g.nunique() > 1:
            b, se, _ = ols_cluster(yy, np.zeros((len(yy), 0)), g)
        else:
            b, se = np.array([yy.mean()]), np.array([yy.std(ddof=1) / np.sqrt(len(yy))])
        cls.append({"class": lab, "n": int(k.sum()), "countries": int(g.nunique()), "mean": float(b[0]),
                    "lo": float(b[0] - 1.96 * se[0]), "hi": float(b[0] + 1.96 * se[0]),
                    "median_pop": float(S1c.ucdb_pop[k].median())})
    jsrc = C.SP["json"] if speed else (INPUTS / f"city_size/results_{M}.json")
    stc = json.load(open(jsrc))["classes"]
    for a, b in zip(cls, stc):
        check(f"{M} class {a['class']} mean", a["mean"], b["mean"], 1e-9, C.label(jsrc))
    mres["classes"] = cls
    # ---- reliability: split-half by video over the L50 localities (agreement_with_speed.py's function), and SE of
    # locality means
    V = X.groupby(["loc", "video"]).y.agg(s="sum", n="size").reset_index()
    V = V[V["loc"].isin(L50.index)]
    rs = []
    V2 = V[V.groupby("loc").video.transform("size") >= 2]
    rng_sh = np.random.default_rng(9)
    for _ in range(200):
        V2 = V2.assign(half=rng_sh.integers(0, 2, len(V2)))
        h = V2.groupby(["loc", "half"])[["s", "n"]].sum()
        h = (h.s / h.n).unstack().dropna()
        r_ = np.corrcoef(h[0], h[1])[0, 1]
        rs.append(2 * r_ / (1 + r_))
    gl = X[X["loc"].isin(L50.index)].groupby("loc")
    # SE of a locality mean with clustering by video: from the mixed-model components
    nv = V.groupby("loc").agg(nvid=("video", "size"), ntr=("n", "sum"))
    se2_loc = mm["var_video"] / nv.nvid + mm["var_track"] / nv.ntr
    mres["reliability"] = {"split_half_sb": float(np.mean(rs)), "split_half_lo": float(np.percentile(rs, 2.5)),
                           "split_half_hi": float(np.percentile(rs, 97.5)),
                           "localities_split": int(V2["loc"].nunique()), "mean_tracks_per_video": float(V.n.sum() /
                                                                                                        len(V)),
                           "median_tracks_per_locality": float(L50.n.median()),
                           "rms_se_of_means": float(np.sqrt(se2_loc.mean())),
                           "true_sd_of_means": float(np.sqrt(max(L50["mean"].var() - se2_loc.mean(), 0))),
                           "true_sd_from_components": float(np.sqrt(mm["var_locality"] + mm["var_country"])),
                           "reliability_from_components": float(np.mean((mm["var_locality"] + mm["var_country"]) /
                                                                        (mm["var_locality"] + mm["var_country"] +
                                                                         se2_loc)))}
    LD = L50.join(se2_loc.rename("se2")).reset_index().rename(columns={"index": "loc"})
    LD.to_csv(OUT / "data" / f"localities_{M}.csv", index=False)
    # ---- controls (crossing level, video FE)
    X["lcrowd"] = np.log10(X.persons_per_min.where(X.persons_per_min > 0))
    mean = X.y.mean()
    ctl = {}
    # crowding (persons per minute) is a segment-level value and the model's context is the segment's
    # bbox file, so both crowding contrasts compare segments = contexts: common-shift constant. Companion status
    # varies between pedestrians of one segment: average derivative.
    CTL_KIND = {"crowding_video_fe": "between", "crowding_locality_fe": "between", "companion_video_fe": "within",
                "companion_vs_alone": "within"}
    C.use_constant("between")
    ctl["crowding_video_fe"] = NS["control_row"]("6a", *NS["within_video"](X, "lcrowd", "video"), "video", mean)
    ctl["crowding_locality_fe"] = NS["control_row"]("6a loc", *NS["within_video"](X, "lcrowd", "video", fe="loc"),
                                                    "video", mean)
    C.use_constant("within")
    if not M.endswith("footpath"):
        K = pd.read_csv(C.SP["companion"], dtype={"track": str, "segment": str})
        Xk = X.merge(K, on=["segment", "track"], how="left")
        Xk = Xk[Xk.frames > 0]
        if not speed:
            # step-frequency tracks carry the joined (confidence-filtered) ids; a 'raw_unfiltered' companion row has
            # an id of the unfiltered file and would match another person. The stored rows used joined ids only.
            Xk = Xk[Xk.ids == "joined"]
        ctl["companion_video_fe"] = NS["control_row"]("6b", *NS["within_video"](Xk, "comp_primary", "video"), "video",
                                                      mean)
        Xa = Xk[(Xk.comp_primary == 1) | (Xk.any_near_loose == 0)]
        ctl["companion_vs_alone"] = NS["control_row"]("6b alone", *NS["within_video"](Xa, "comp_primary", "video"),
                                                      "video", mean)
        ctl["companion_share"] = float(Xk.comp_primary.mean())
    cst = pd.read_csv(C.SP["controls"]) if speed else pd.read_csv(INPUTS / f"city_size/controls_{M}.csv")
    for key, lab in (("crowding_video_fe", "6a crowding: log10 persons/min, video FE"),
                     ("companion_video_fe", "6b companion (primary) vs not, video FE, all P"),
                     ("crowding_locality_fe", "6a crowding, LOCALITY FE (after plan)")):
        if key in ctl:
            s = cst[(cst.control == lab) & (cst.cluster == "video")]
            if len(s):
                check(f"{M} control {key}", ctl[key]["b"], float(s.iloc[0].b), 5e-6, C.SP_SRC["controls"] if speed
                      else f"inputs/city_size/controls_{M}.csv")
    for k, v in ctl.items():
        if isinstance(v, dict):
            v["pct"] = 100 * v["b"] / mean
            v["pct_lo"], v["pct_hi"] = 100 * v["lo"] / mean, 100 * v["hi"] / mean
            if speed:
                a_, dd_ = CONV[CTL_KIND[k]]
                v["constant"] = CTL_KIND[k]
                v["real_pct"] = v["pct"] / a_
                dr = 100 * RNG.normal(v["b"], v["se"], ND) / dd_ / mean
                v["real_pct_lo"], v["real_pct_hi"] = (float(np.quantile(dr, q)) for q in (.025, .975))
    mres["controls"] = ctl
    res[M] = mres
    for key, *_ in SPECS:
        TAB.append({"measure": M, "spec": key, **{k: v for k, v in rows[key].items() if not isinstance(v,
                                                                                                       (dict, list))}})
    print(M, "done", {k: round(rows[k]["pct"], 3) for k in rows}, flush=True)

pd.DataFrame(TAB).to_csv(OUT / "data" / "city_size_rows.csv", index=False, float_format="%.6g")

# wealth: GDP row for speed reproduces wealth_city_size.csv (+ log10 GDP, GHSL)
wcs = pd.read_csv(C.SP["wealth_city_size"])
s = wcs[(wcs.measure == "speed P") & (wcs.spec == "+ log10 GDP")].iloc[0]
check("P_speed gdp_ghsl slope", res["P_speed"]["rows"]["gdp_ghsl"]["slope"], float(s.b), 5e-6,
      C.SP_SRC["wealth_city_size"])
check("P_speed gdp_ghsl n", res["P_speed"]["rows"]["gdp_ghsl"]["n_localities"], float(s.n), 0,
      C.SP_SRC["wealth_city_size"])
wr = pd.read_csv(C.SP["wealth_rows"])
res["wealth"] = {f"{r.measure}|{r.row}": {k: (None if pd.isna(getattr(r, k)) else float(getattr(r, k)))
                                          for k in ("n", "countries", "b", "se", "lo", "hi", "pct", "pct_lo", "pct_hi",
                                                    "spearman")} for r in wr.itertuples()}
res["wealth_source"] = C.SP_SRC["wealth_rows"] + " (wealth_checks.py)"
# the GDP gradient of crossing speed compares localities and countries, so it is a between-locality
# difference: real units = stored % (as estimated) / common-shift constant, CI from draws of b ~ N(b, se) over the
# constant's log-normal draws (own RNG, so no other number's draws change). The as-estimated values stay in pct*.
RNG_W = np.random.default_rng(20261228)
for key, w in res["wealth"].items():
    if not key.startswith("speed P|") or w["pct"] is None or w["pct_lo"] is None:
        continue
    m_row = 100 * w["b"] / w["pct"]                       # mean of the row's locality means (pct = 100 b / mean)
    check(f"wealth {key}: CI = b +- 1.96 se (stored)", 100 * (w["b"] + 1.96 * w["se"]) / m_row, w["pct_hi"], 5e-4,
          C.SP_SRC["wealth_rows"])
    d = 100 * RNG_W.normal(w["b"], w["se"], ND) / KBD / m_row
    w.update(real_pct=w["pct"] / KB, real_pct_lo=float(np.quantile(d, .025)), real_pct_hi=float(np.quantile(d, .975)),
             mean_row=m_row, constant="between")
# reproduction of the stored 'alone' row from the build's own locality means (>= 50 tracks, log10 GDP per head)
_lp = pd.read_csv(OUT / "data" / "localities_P_speed.csv").dropna(subset=["lppp"])
_b, _se, _ = ols_cluster(_lp["mean"].to_numpy(), _lp[["lppp"]].to_numpy(), _lp.iso3)
_w = res["wealth"]["speed P|1 alone"]
check("wealth speed alone: slope (build means)", float(_b[1]), _w["b"], 5e-6, C.SP_SRC["wealth_rows"])
check("wealth speed alone: SE (build means)", float(_se[1]), _w["se"], 5e-6, C.SP_SRC["wealth_rows"])
check("wealth speed alone: localities (build means)", len(_lp), _w["n"], 0, C.SP_SRC["wealth_rows"])
check("wealth speed alone: % as estimated (build means)", 100 * float(_b[1]) / _lp["mean"].mean(), _w["pct"], 5e-4,
      C.SP_SRC["wealth_rows"])

# ============================================================================== agreement of the measures per locality
PL = pd.read_csv(OUT / "data" / "localities_P_speed.csv").set_index("loc")["mean"]
LM = pd.read_csv(INPUTS / "step_frequency/locality_means_v2.csv", index_col=[0, 1])
ag = {}
for meas, lab in (("crossers", "crossers"), ("other", "footpath")):
    lm = LM.loc[meas]["mean"]
    lm.index = lm.index.astype(int)
    j = pd.concat([lm.rename("sf"), PL.rename("p")], axis=1, join="inner").dropna()
    r = float(j.corr().iloc[0, 1])
    n = len(j)
    z = np.arctanh(r)
    lo, hi = np.tanh(z - 1.96 / np.sqrt(n - 3)), np.tanh(z + 1.96 / np.sqrt(n - 3))
    a = pd.read_csv(C.SP["agree"]).query("estimator == 'v2' and measure == @lab").iloc[0]
    check(f"agreement r P vs SF v2 {lab}", r, float(a.r), 5e-5, C.SP_SRC["agree"])
    k = np.sqrt(a.rel_sf * a.rel_p)
    ag[lab] = {"n": n, "r": r, "lo": float(lo), "hi": float(hi), "rel_sf": float(a.rel_sf), "rel_p": float(a.rel_p),
               "r_corrected": r / k, "rc_lo": lo / k, "rc_hi": hi / k,
               "spearman": float(stats.spearmanr(j.sf, j.p)[0])}
    j.reset_index().rename(columns={"index": "loc"}).to_csv(OUT / "data" / f"agree_P_sf_v2_{lab}.csv", index=False)
cj = json.load(open(INPUTS / "step_frequency/analysis_v2.json"))["agreement"]["crossers_vs_footpath"]
ag["crossers_vs_footpath"] = {k: float(v) for k, v in cj.items()}
res["agreement"] = ag

# ============================================================================== the step-frequency analysis of
# locality_analysis.py
cad = json.load(open(INPUTS / "step_frequency/analysis_v2.json"))
res["step_frequency_analysis"] = {"reliability": {m: {k: cad["reliability_and_checks"][m][k]
                                                      for k in ("localities", "split_half_sb_mean",
                                                                "split_half_sb_2_5", "split_half_sb_97_5")}
                                                  for m in ("crossers", "other")},
                                  "variance_shares": {m: cad["reliability_and_checks"][m][
                                      "shares_locality_video_track"] for m in ("crossers", "other")},
                                  "counts": cad["counts"]}
ct = pd.read_csv(INPUTS / "step_frequency/table_v2.csv")
res["step_frequency_analysis"]["table"] = ct.to_dict(orient="records")
# reproduce its primary row (mapping, OLS clustered, >= 30 crossers / >= 100 footpath) from its locality means
for meas, lab in (("crossers", "crossers"), ("other", "footpath")):
    d = LM.loc[meas].copy()
    d.index = d.index.astype(int)
    d = d[d.population_locality > 0]
    b, se, _ = ols_cluster(d["mean"].to_numpy(), np.log10(d.population_locality.to_numpy())[:, None], d.iso3)
    pct = 100 * b[1] / d["mean"].mean()
    res["step_frequency_analysis"][f"primary_{lab}_pct_build"] = [
        pct, 100 * (b[1] - 1.96 * se[1]) / d["mean"].mean(), 100 * (b[1] + 1.96 * se[1]) / d["mean"].mean(), len(d)]
    rep = {"crossers": 0.15, "footpath": 0.26}[lab]
    check(f"step-frequency analysis, primary {lab} % per tenfold (2 decimals)", round(pct, 2), rep, 0.011,
          "recorded when the definition was chosen")

# ============================================================================== estimator v2 criteria
ca = pd.read_csv(INPUTS / "step_frequency/candidates.csv")
c2 = ca[(ca.q.round(2) == 20.58) & (ca.m == 0.10) & (ca.octave == "v1") & (ca.dom == 1.0) & (ca.dur == 3.0) &
        (ca.h == 0.08)]
assert len(c2) == 1, len(c2)
c2 = c2.iloc[0]
res["estimator_v2"] = {k: (float(c2[k]) if not isinstance(c2[k], str) else c2[k]) for k in
                       ("n_person_valid", "n_crossers_valid", "n_footpath_valid", "fv_car", "fv_bus", "fv_truck",
                        "fv_max", "moto_rider_valid_rate", "synth_worst_cell_medrelerr", "waymo_n", "waymo_rho",
                        "person_loR")}
res["estimator_v2"]["candidates"] = int(len(ca))
check("v2 valid persons", res["estimator_v2"]["n_person_valid"], 401432, 0, "recorded when the definition was chosen")

# ============================================================================== Argoverse 2 facts  for the text
cpl = json.load(open(INPUTS / "lidar/av2_completeness.json"))
t11 = json.load(open(INPUTS / "lidar/av2_tests.json"))
rows11 = {r["row"]: r for r in t11["rows"]}
res["av2"] = {"completeness": cpl, "tests_rows": rows11, "waymo": t11["waymo"], "pooled": t11["pooled"],
              "rate20": {k: t11[k] for k in ("rate20_window", "rate20_full", "rate20_sf_window", "rate20_sf_full")},
              "waymo_position_vs_label": t11["waymo_position_vs_label"], "compare": bcmp,
              "sources": "inputs/lidar/{av2_completeness.json, av2_tests.json, comparison.json}"}
check("AV2 r (window)", res["av2_model"]["r"], rows11["window (primary)"]["r"], 1e-9, "inputs/lidar/av2_tests.json")

# ============================================================================== save
json.dump(res, open(OUT / "results_main.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item")
          else str(o))
R = pd.DataFrame(repro)
R.to_csv(OUT / "reproduction.csv", index=False, float_format="%.8g")
print(R[~R.ok].to_string() if (~R.ok).any() else f"all {len(R)} reproduction checks pass")
print(json.dumps(res["waymo_elasticity"], indent=1))
print(json.dumps({k: v for k, v in res["lidar_elasticity"].items() if k != "method"}, indent=1))

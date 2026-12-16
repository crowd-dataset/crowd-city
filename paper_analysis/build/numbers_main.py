"""numbers.tex (one macro per number), numbers.csv (value, unit, source, script) and tables/city_size.tex from
output/results_main.json (main_results.py). Usage: .venv/bin/python build/numbers_main.py"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import OUTPUT  # noqa: E402

BUILD = OUTPUT
R = json.load(open(BUILD / "results_main.json"))
ROWS = pd.read_csv(BUILD / "data" / "city_size_rows.csv")
SCRIPT_A, SCRIPT_N = "build/main_results.py", "build/numbers_main.py"
RES_J = "output/results_main.json"
MAC = []


def num(v, nd, sign=False):
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "-")


def tex(s):
    return "\\ensuremath{" + s.replace("-", "{-}").replace(" ", "\\ ") + "}"


def add(name, value, nd=2, unit="", desc="", source=RES_J, sign=False, text=None, script=SCRIPT_A):
    assert name.isalpha(), name
    s = text if text is not None else (f"{int(round(value)):,}".replace(",", "{,}") if nd == 0 else num(value, nd,
                                                                                                        sign))
    MAC.append({"macro": "\\" + name, "value": value if text is None else value, "formatted": s, "unit": unit,
                "description": desc, "source": source, "script": script})


def add_ci(name, v, lo, hi, nd=2, unit="", desc="", source=RES_J, sign=True):
    add(name, v, nd, unit, desc, source, sign)
    add(name + "Lo", lo, nd, unit, desc + " (95 % CI lower)", source, sign)
    add(name + "Hi", hi, nd, unit, desc + " (95 % CI upper)", source, sign)
    add(name + "CI", v, nd, unit, desc + " with 95 % CI", source,
        text=f"{num(v, nd, sign)} [{num(lo, nd, sign)}, {num(hi, nd, sign)}]")


SENSN = {"primary": "Primary", "lidarratio": "LidarRatio", "dashcam": "Dashcam", "roadrule": "RoadRule",
         "waymo": "Waymo", "av2": "AvTwo", "nocorr": "NoCorr"}
MT = {"P_speed": "Speed", "sf_v2_crossers": "SfCross", "sf_v2_footpath": "SfFoot"}
ST = {"pooled_ghsl": "PoolGhsl", "pooled_map": "PoolMap", "within_ghsl": "WithinGhsl", "within_map": "WithinMap",
      "gdp_ghsl": "GdpGhsl", "gdp_map": "GdpMap"}
MDESC = {"P_speed": "crossing speed", "sf_v2_crossers": "step frequency v2, crossers",
         "sf_v2_footpath": "step frequency v2, footpath"}

# ------------------------------------------------------------------------- calibration and literature
cal = R["calibration"]
add("calAD", cal["average_derivative"], 2, "", "calibration average derivative (model on lidar)",
    "output/calibration.json")
add("calADLo", cal["ci95"][0], 2, "", "calibration AD 95 % CI lower", "output/calibration.json")
add("calADHi", cal["ci95"][1], 2, "", "calibration AD 95 % CI upper", "output/calibration.json")
add("calN", cal["n_tracks"], 0, "tracks", "lidar tracks of the calibration (Waymo + Argoverse 2, pooled)",
    "output/calibration.json")
for k, nm, lab in (("waymo", "Waymo", "Waymo out-of-sample"), ("av2", "AvTwo", "Argoverse 2 primary window")):
    c = cal["by_dataset"][k]
    add(f"calAD{nm}", c["average_derivative"], 2, "", f"average derivative, {lab} alone", "output/calibration.json")
    add(f"calAD{nm}Lo", c["ci95"][0], 2, "", f"average derivative, {lab} alone, 95 % CI lower",
        "output/calibration.json")
    add(f"calAD{nm}Hi", c["ci95"][1], 2, "", f"average derivative, {lab} alone, 95 % CI upper",
        "output/calibration.json")
    add(f"calN{nm}", c["n_tracks"], 0, "tracks", f"tracks, {lab}", "output/calibration.json")
# common-shift constant (differences between localities or videos) and its ingredients, all from
# calibration.json "common_shift" (from lidar_response.json)
cs = cal["common_shift"]
SCJ = "output/calibration.json (common_shift; from inputs/lidar/lidar_response.json)"
for nm, e, desc in (("calCS", cs, "between-segment constant: AD_L x E_common_X / E_solo_L (dashcam transfer; divides "
                     "differences between segments, localities, countries)"), ("calRatio", cs["ratio"],
                                                                               "ratio of the model's response "
                                                                               "to a common shift to its response "
                                                                               "to a solo shift, pooled lidar"),
                    ("calRespCommon", cs["elasticity_common"], "elasticity of the mean estimate, common shift "
                     "x0.95/x1.05, pooled lidar"), ("calRespSolo", cs["elasticity_solo"],
                                                    "elasticity of the mean estimate, solo shift x0.95/x1.05, "
                                                    "pooled lidar"), ("calDirectCS", cs["direct_derivative"],
                                                                      "direct common-shift derivative (m/s "
                                                                      "of mean estimate per m/s), pooled lidar"),
                    ("calRatioOos", cs["ratio_out_of_sample"], "common/solo ratio on the truly out-of-sample tracks"),
                    ("calADRoadRule", cs["road_rule_ad"],
                     "average derivative, Waymo road-rule picks, out-of-sample tracks"),
                    ("calCSWaymo", cs["waymo_ad_times_ratio"], "Waymo AD x Waymo common/solo ratio (joint bootstrap)"),
                    ("calCSAvTwo", cs["av2_ad_times_ratio"], "Argoverse 2 AD x Argoverse 2 common/solo ratio "
                     "(joint bootstrap)")):
    add(nm, e["value"], 3 if nm == "calCS" else 2, "", desc, SCJ)
    add(nm + "Lo", e["ci95"][0], 3 if nm == "calCS" else 2, "", desc + " (95 % CI lower)", SCJ)
    add(nm + "Hi", e["ci95"][1], 3 if nm == "calCS" else 2, "", desc + " (95 % CI upper)", SCJ)
add("calCSTwo", cs["value"], 2, "", "common-shift constant, two decimals", SCJ)
add("calCSTwoLo", cs["ci95"][0], 2, "", "common-shift constant, two decimals, CI lower", SCJ)
add("calCSTwoHi", cs["ci95"][1], 2, "", "common-shift constant, two decimals, CI upper", SCJ)
add("calCSRoadRule", cs["road_rule_times_ratio"]["value"], 2, "", "road-rule AD x pooled ratio (sensitivity constant)",
    SCJ)
add("calRatioOosN", cs["ratio_out_of_sample"]["n_tracks"], 0, "tracks",
    "truly out-of-sample lidar tracks (Waymo validation + Argoverse 2)", SCJ)
add("calADRoadRuleN", cs["road_rule_ad"]["n_tracks"], 0, "tracks", "Waymo road-rule picks, out-of-sample tracks", SCJ)
add("calADRoadRuleRec", cs["road_rule_ad"]["recordings"], 0, "recordings", "recordings of those", SCJ)
add("calCSFactor", cal["average_derivative"] / cs["value"], 2, "", "factor on between-locality real-unit values: "
    "AD / common-shift constant", SCJ)
# dashcam transfer. calCS* = between-segment constant AD_L x E_common_X / E_solo_L (above); within-segment
# constant calWS* = AD_L x E_solo_X / E_solo_L; ingredients from calibration.json (conversion_constants.json)
S21 = "output/calibration.json (common_shift / within_segment; from inputs/lidar/conversion_constants.json)"
ws, dc = cal["within_segment"], cs["dashcam"]
for nm, e, nd, desc in (("calWS", ws, 3, "within-segment constant: AD_L x E_solo_X / E_solo_L (divides "
                         "contrasts within a segment)"), ("calWSTwo", ws, 2, "within-segment constant, two decimals"),
                        ("calXRespCommon", dc["elasticity_common"], 2,
                         "response of the mean estimate to a x0.95/x1.05 "
                         "change shared by every pedestrian of the segment, dashcam tracks"),
                        ("calXRespSolo", dc["elasticity_solo"], 2, "same, change of the track alone, dashcam tracks"),
                        ("calXRatio", dc["ratio"], 2, "dashcam common/solo response ratio"),
                        ("calTransCommon", cs["transfer_common"], 2,
                         "transfer factor between segments: E_common_X / E_solo_L"),
                        ("calTransSolo", cs["transfer_solo"], 2,
                         "transfer factor within a segment: E_solo_X / E_solo_L"), ("calLidarCS", cs["lidar_ratio"], 3,
                                                                                    "lidar-only common-shift "
                                                                                    "constant AD_L x E_c_L / E_solo_L "
                                                                                    "(previous primary)")):
    add(nm, e["value"], nd, "", desc, S21)
    add(nm + "Lo", e["ci95"][0], nd, "", desc + " (95 % CI lower)", S21)
    add(nm + "Hi", e["ci95"][1], nd, "", desc + " (95 % CI upper)", S21)
for k, nm, u in (("tracks", "calXTracks", "tracks"), ("segments", "calXSegments", "segments"),
                 ("videos", "calXVideos", "videos"), ("localities", "calXLoc", "localities")):
    add(nm, dc[k], 0, u, f"dashcam sample of the response: {k}", S21)
add("calXRespClassMin", min(dc["elasticity_common_by_class"].values()), 2, "",
    "dashcam common response, smallest over the six city-size classes", S21)
add("calXRespClassMax", max(dc["elasticity_common_by_class"].values()), 2, "",
    "dashcam common response, largest over the six city-size classes", S21)
pm = R["pooled_model"]
add("pooledModelR", pm["r"], 2, "", "Pearson r, model estimate vs lidar speed, Waymo + Argoverse 2 pooled")
add_ci("pooledModelRCI", pm["r"], *R["av2"]["pooled"]["r_ci"], 2, "", "pooled r with log bootstrap CI ", sign=False)
wm = R["waymo_model"]
add("waymoModelR", wm["r"], 2, "", "Pearson r, model estimate vs lidar speed (Waymo out-of-sample)")
add("waymoRecordings", wm["recordings"], 0, "recordings", "Waymo recordings of the out-of-sample tracks")
add("waymoMeanLidar", wm["mean_lidar"], 2, "m/s", "mean lidar speed, Waymo out-of-sample tracks")
add("waymoMAE", wm["mae"], 2, "m/s", "mean absolute error of the model, Waymo out-of-sample")
L = R["literature"]
add("classicFtPerTenfold", L["classic_fts_per_tenfold"], 2, "ft/s per tenfold",
    "classic slope (Bornstein & Bornstein 1976)", "literature")
add("classicPerTenfold", L["classic_fts_per_tenfold"] * 0.3048, 3, "m/s per tenfold", "classic slope in m/s",
    "literature")
add("classicPlaces", L["classic_places"], 0, "places", "places in the classic study", "literature")
add("classicR", L["classic_r"], 2, "", "r of the classic relation", "literature")
add("classicBeta", R["classic_beta_at_mean"], 3, "", "classic exponent at our mean speed: 0.262/(v ln10)")
add("classicPct", R["classic_pct_per_tenfold_at_mean"], 1, "% per tenfold", "classic slope as % of our mean speed")
add("classicBetaMedianPop", R["classic_bornstein_local_beta_at_median_pop"], 3, "",
    "local exponent of the Bornstein line at our median GHSL population")
add("bettencourtBeta", L["bettencourt_beta"], 2, "", "Bettencourt et al. 2007 exponent for walking speed",
    "literature")
add("bettencourtPM", L["bettencourt_pm"], 2, "", "Bettencourt et al. 2007, +- of the exponent", "literature")
add("epsLit", L["eps_lit"], 2, "", "elasticity of speed w.r.t. step frequency, 1/(1-0.54), Collins & Kuo 2013",
    "literature")
add("epsLitLo", L["eps_lit_sd_range"][0], 2, "", "epsLit at beta - 1 s.d.", "literature")
add("epsLitHi", L["eps_lit_sd_range"][1], 2, "", "epsLit at beta + 1 s.d.", "literature")
add("epsWuLo", L["eps_wu_range"][0], 2, "", "elasticity at step-length exponent 0.45 (Wu et al. 2019 range)",
    "literature")
add("epsWuHi", L["eps_wu_range"][1], 2, "", "elasticity at step-length exponent 0.73 (Wu et al. 2019 range)",
    "literature")
add("stepLengthBetaCK", L["collins_kuo_beta"], 2, "", "step length exponent on speed, Collins & Kuo 2013",
    "literature")
we = R["waymo_elasticity"]
add_ci("epsWaymo", we["eps_reverse"], *we["eps_reverse_ci"], 2, "", "elasticity of speed w.r.t. step frequency "
       "v2 (Waymo, 1/slope ln f on ln v)", sign=False)
add("epsWaymoDirect", we["eps_direct_attenuated"], 2, "", "slope ln v on ln f (attenuated lower bound), Waymo")
add("epsWaymoN", we["n"], 0, "tracks", "Waymo tracks valid under v2")
add("epsWaymoRecordings", we["recordings"], 0, "recordings", "Waymo recordings of the v2-valid tracks")
add("waymoSfRho", we["spearman"], 2, "", "Spearman rho, v2 step frequency vs lidar speed (Waymo)")
add("waymoSfStepFreqExp", we["slope_lnf_on_lnv"], 2, "", "slope of ln step frequency on ln lidar speed")
le = R["lidar_elasticity"]
add_ci("epsLidar", le["eps_reverse"], *le["eps_reverse_ci"], 2, "",
       "elasticity of speed w.r.t. step frequency v2, Waymo + Argoverse 2 pooled (1/slope ln f on ln v)", sign=False)
add("epsLidarDirect", le["eps_direct_attenuated"], 2, "", "slope ln v on ln f (attenuated lower bound), pooled")
add("epsLidarN", le["n"], 0, "tracks", "v2-valid tracks, Waymo + Argoverse 2 pooled")
add("epsLidarLogs", le["logs"], 0, "recordings/logs", "Waymo recordings + Argoverse 2 logs of the pooled "
    "v2-valid tracks")
add("lidarSfRho", le["spearman"], 2, "", "Spearman rho, v2 step frequency vs lidar speed, pooled")
add("lidarSfStepFreqExp", le["slope_lnf_on_lnv"], 2, "", "slope of ln step frequency on ln lidar speed, pooled")
add("epsAvTwoAlone", le["av2_alone_eps_reverse"], 2, "", "elasticity, Argoverse 2 alone (21 tracks; descriptive)")

# ------------------------------------------------------------------------- Argoverse 2
A = R["av2"]
cp = A["completeness"]
pr = A["tests_rows"]["window (primary)"]
fu = A["tests_rows"]["full portrait"]
S11 = "inputs/lidar/"
add("avTwoLogsListed", cp["listing_logs"], 0, "logs", "Argoverse 2 sensor logs listed (train + val)",
    S11 + "av2_completeness.json")
add("avTwoLogsTrain", cp["listing_split"]["train"], 0, "logs", "Argoverse 2 train logs", S11 + "av2_completeness.json")
add("avTwoLogsVal", cp["listing_split"]["val"], 0, "logs", "Argoverse 2 val logs", S11 + "av2_completeness.json")
add("avTwoLogsPed", cp["logs_with_ped3s"], 0, "logs", "logs with >= 1 pedestrian in the front camera for >= 3 s",
    S11 + "av2_completeness.json")
add("avTwoPedTracks", cp["ped3s_tracks"], 0, "tracks", "such pedestrian cuboid tracks", S11 + "av2_completeness.json")
add("avTwoFrames", cp["r10"]["frames_total"], 0, "frames", "10 Hz frames prepared", S11 + "av2_completeness.json")
add("avTwoPersonTracks", cp["r10"]["person_tracks_total"], 0, "tracks", "person tracks of the CROWD tracker, 10 Hz",
    S11 + "av2_completeness.json")
add("avTwoCamLidarGapMs", cp["r10"]["max_cam_lidar_gap_ms"]["median"], 1, "ms",
    "median of each log's largest camera-lidar gap", S11 + "av2_completeness.json")
fw, ff = A["compare"]["av2_window"]["funnel"], A["compare"]["av2_full"]["funnel"]
for f, nm, lab in ((fw, "", "primary window"), (ff, "Full", "full portrait")):
    add(f"avTwo{nm}Picks", f["picks"], 0, "tracks", f"CROWD detector picks, {lab}", S11 + "comparison.json")
    add(f"avTwo{nm}Associated", f["associated"], 0, "tracks", f"picks associated with a lidar cuboid, {lab}",
        S11 + "comparison.json")
    add(f"avTwo{nm}AssocPct", 100 * f["associated"] / f["picks"], 0, "%", f"association rate, {lab}",
        S11 + "comparison.json")
    add(f"avTwo{nm}Reliable", f["reliable"], 0, "tracks", f"associated and reliable, {lab}", S11 + "comparison.json")
    add(f"avTwo{nm}N", f["final_population"], 0, "tracks", f"final population, {lab}", S11 + "comparison.json")
    add(f"avTwo{nm}Logs", f["logs"], 0, "logs", f"logs of the final population, {lab}", S11 + "comparison.json")
    add(f"avTwo{nm}RejSceneMotion", f["reject_reasons_associated"]["insufficient_scene_motion_references"], 0,
        "tracks", f"associated tracks rejected for insufficient scene-motion references, {lab}",
        S11 + "comparison.json")
for c, n in fw["cities"].items():
    add(f"avTwoCity{c.capitalize()}", n, 0, "tracks", f"primary population tracks in {c}", S11 + "comparison.json")
add("avTwoCities", len(fw["cities"]), 0, "cities", "cities in the primary population", S11 + "comparison.json")
for row, nm in ((pr, ""), (fu, "Full")):
    add_ci(f"avTwo{nm}R", row["r"], *row["r_ci"], 2, "", "Pearson r, model vs lidar, Argoverse 2",
           S11 + "av2_tests.json", sign=False)
    add_ci(f"avTwo{nm}AD", row["AD"], *row["AD_ci"], 2, "", "average derivative, Argoverse 2", S11 + "av2_tests.json",
           sign=False)
    add_ci(f"avTwo{nm}MeanErr", row["mean_err"], *row["mean_err_ci"], 2, "m/s", "mean error est - lidar, Argoverse 2",
           S11 + "av2_tests.json")
    add_ci(f"avTwo{nm}ErrDist", row["err_slope_distance_m"], *row["err_slope_distance_m_ci"], 3, "m/s per m",
           "error trend with distance", S11 + "av2_tests.json")
    add_ci(f"avTwo{nm}ErrBoxH", row["err_slope_median_box_h"], *row["err_slope_median_box_h_ci"], 2,
           "m/s per unit box height", "error trend with box height (fraction of window)", S11 + "av2_tests.json")
    add_ci(f"avTwo{nm}ErrEgo", row["err_slope_ego_speed_mps"], *row["err_slope_ego_speed_mps_ci"], 3, "m/s per m/s",
           "error trend with ego speed", S11 + "av2_tests.json")
    add(f"avTwo{nm}DistMedian", row["distance_median"], 1, "m", "median distance", S11 + "av2_tests.json")
    add(f"avTwo{nm}BoxHMedian", row["box_h_median"], 2, "", "median box height, fraction of the image height",
        S11 + "av2_tests.json")
pw = A["pooled"]
add_ci("pooledAD", pw["AD"], *pw["AD_ci"], 2, "", "average derivative, pooled (= calAD)", S11 + "av2_tests.json",
       sign=False)
add_ci("pooledMeanErr", pw["mean_err"], *pw["mean_err_ci"], 2, "m/s", "mean error, pooled", S11 + "av2_tests.json")
cw = A["compare"]
for key, nm in (("av2_window", "AvTwo"), ("waymo", "Waymo"), ("pooled_window", "Pooled")):
    for v in ("v1", "v2"):
        q = cw[key]["sf"][v]
        add_ci(f"sfRho{nm}{v.upper().replace('V1', 'One').replace('V2', 'Two')}", q["rho"], *q["rho_ci"], 2, "",
               f"Spearman, step frequency {v} vs lidar speed, {key}", S11 + "comparison.json", sign=False)
        add(f"sfN{nm}{v.upper().replace('V1', 'One').replace('V2', 'Two')}", q["n_valid"], 0, "tracks",
            f"valid tracks, step frequency {v}, {key}", S11 + "comparison.json")
    add_ci(f"staturePert{nm}", cw[key]["elasticity"], *cw[key]["elasticity_ci95"], 2, "",
           f"stature elasticity (model perturbation), {key}", S11 + "comparison.json")
for k, nm, lab in (("rate20_window", "RateSpeed", "speed, window"), ("rate20_full", "RateSpeedFull", "speed, full"),
                   ("rate20_sf_window", "RateSf", "step frequency v1, window"), ("rate20_sf_full", "RateSfFull",
                                                                                 "step frequency v1, full")):
    q = A["rate20"][k]
    add_ci(f"avTwo{nm}", q["median_ratio"], *q["ci"], 3, "", f"20 Hz / 10 Hz median ratio, {lab}",
           S11 + "av2_tests.json", sign=False)
    add(f"avTwo{nm}N", q["n"], 0, "tracks", f"pairs, 20 Hz / 10 Hz, {lab}", S11 + "av2_tests.json")
wp = A["waymo_position_vs_label"]
add("waymoPosFrames", wp["frames"], 0, "frames", "Waymo frames, position-based vs label velocity",
    S11 + "av2_tests.json")
add("waymoPosTracks", wp["tracks"], 0, "tracks", "Waymo tracks, position-based vs label velocity",
    S11 + "av2_tests.json")
add("waymoPosFrameR", wp["frame_r"], 4, "", "per-frame r, position-based vs label velocity (Waymo)",
    S11 + "av2_tests.json")
add("waymoPosFrameBias", wp["frame_bias_mean"], 3, "m/s", "per-frame mean bias, position-based - label",
    S11 + "av2_tests.json")
add("waymoPosTrackR", wp["track_median_r"], 4, "", "median per-track r, position-based vs label",
    S11 + "av2_tests.json")
add("waymoPosTrackBias", wp["track_median_bias_mean"], 3, "m/s", "median per-track mean bias", S11 + "av2_tests.json")

# ------------------------------------------------------------------------- estimator v2
ev = R["estimator_v2"]
add("vTwoCandidates", ev["candidates"], 0, "candidates", "candidate estimators screened",
    "inputs/step_frequency/candidates.csv")
for k, nm, nd, u in (("n_person_valid", "vTwoValidPersons", 0, "tracks"), ("n_crossers_valid", "vTwoValidCrossers", 0,
                                                                           "tracks"),
                     ("n_footpath_valid", "vTwoValidFootpath", 0, "tracks")):
    add(nm, ev[k], nd, u, f"v2 {k}", "inputs/step_frequency/candidates.csv")
add("vTwoVehicleFalseValid", 100 * ev["fv_max"], 2, "%", "largest vehicle false-valid rate (car, bus, truck), v2",
    "inputs/step_frequency/candidates.csv")
add("vTwoRiderValid", 100 * ev["moto_rider_valid_rate"], 1, "%", "motorcycle riders valid under v2",
    "inputs/step_frequency/candidates.csv")
add("vTwoSynthErr", 100 * ev["synth_worst_cell_medrelerr"], 1, "%", "worst synthetic cell, median relative error, v2",
    "inputs/step_frequency/candidates.csv")
add("vTwoEdgeRatio", ev["person_loR"], 2, "", "person low-edge density ratio, v2",
    "inputs/step_frequency/candidates.csv")

# ------------------------------------------------------------------------- per measure
for M, t in MT.items():
    m = R[M]
    d = MDESC[M]
    u = "m/s" if M == "P_speed" else "Hz"
    add(f"n{t}Tracks", m["tracks_after_drive_limit"], 0, "tracks", f"{d}: tracks after the drive limit")
    add(f"n{t}Videos", m["videos"], 0, "videos", f"{d}: videos")
    add(f"n{t}LocAll", m["localities_all"], 0, "localities", f"{d}: localities with any track")
    add(f"n{t}CtyAll", m["countries_all"], 0, "countries", f"{d}: countries with any track")
    add(f"n{t}Loc", m["localities_50"], 0, "localities", f"{d}: localities with >= 50 tracks")
    add(f"n{t}Cty", m["countries_50"], 0, "countries", f"{d}: countries of those")
    add(f"n{t}TracksIn", m["tracks_in_50"], 0, "tracks", f"{d}: tracks in localities with >= 50")
    add(f"n{t}LocGhsl", m["localities_ghsl"], 0, "localities", f"{d}: localities with >= 50 and a GHSL centre")
    add(f"n{t}CtyGhsl", m["countries_ghsl"], 0, "countries", f"{d}: countries of those")
    add(f"mean{t}", m["mean_of_means"], 2 if M == "P_speed" else 3, u, f"{d}: mean of locality means")
    add(f"sd{t}", m["sd_of_means"], 3, u, f"{d}: SD of locality means")
    add(f"sd{t}Pct", 100 * m["sd_of_means"] / m["mean_of_means"], 1, "%", f"{d}: SD of locality means, % of mean "
        f"(as estimated)")
    add(f"trackSd{t}", m["track_sd"], 2, u, f"{d}: SD over tracks")
    rel = m["reliability"]
    add_ci(f"rel{t}", rel["split_half_sb"], rel["split_half_lo"], rel["split_half_hi"], 2, "",
           f"{d}: split-half (by video, Spearman-Brown) reliability of locality means, >= 50 tracks", sign=False)
    add(f"rmsSe{t}", rel["rms_se_of_means"], 3, u, f"{d}: RMS standard error of locality means (variance components)")
    add(f"trueSd{t}", rel["true_sd_of_means"], 3, u, f"{d}: SD of locality means net of sampling noise")
    add(f"trueSd{t}Pct", 100 * rel["true_sd_of_means"] / m["mean_of_means"], 1, "%",
        f"{d}: same, % of mean (as estimated)")
    if M == "P_speed":
        add("trueSdSpeedRealPct", 100 * rel["true_sd_of_means"] / cs["value"] / m["mean_of_means"], 1, "%",
            "crossing speed: SD of locality means net of noise, real units (/common-shift constant), % of mean")
        add("sdSpeedReal", m["real_sd_of_means"], 3, "m/s",
            "crossing speed: SD of locality means / common-shift constant")
    vs = m["extra"]["variance_shares"]
    for k, nm in (("track", "Track"), ("video", "Video"), ("locality", "Locality"), ("country", "Country")):
        add(f"vs{t}{nm}", 100 * vs[k], 1, "%", f"{d}: variance share of {k} (ML mixed model, GHSL sample)")
    mx = m["extra"]["mixed"]
    add_ci(f"mixed{t}Pct", mx["pct"], 100 * (mx["slope"] - 1.96 * mx["se"]) / m["mean_of_means"],
           100 * (mx["slope"] + 1.96 * mx["se"]) / m["mean_of_means"], 2, "% per tenfold (as estimated)",
           f"{d}: crossing-level mixed model slope on log10 GHSL")
    for k, nm in (("thr30", "ThrThirty"), ("thr100", "ThrHundred"), ("density", "Density"),
                  ("no_suburbs", "NoSuburbs")):
        e = m["extra"][k]
        add(f"{nm}{t}Pct".replace(nm, nm[0].lower() + nm[1:], 1), e["pct"], 2, "% per tenfold (as estimated)",
            f"{d}: row {k}, % of mean per tenfold", sign=True)
    # rows
    for key, s in ST.items():
        r = ROWS[(ROWS.measure == M) & (ROWS.spec == key)].iloc[0]
        p = f"{s}{t}"
        add(f"n{p}", r.n_localities, 0, "localities", f"{d}, {key}: localities")
        add(f"c{p}", r.n_countries, 0, "countries", f"{d}, {key}: countries")
        add_ci(f"est{p}", r.slope, r.lo, r.hi, 4, f"{u} per tenfold (as estimated)", f"{d}, {key}: slope as estimated")
        add_ci(f"pct{p}", r.pct, r.pct_lo, r.pct_hi, 2, "% per tenfold (as estimated)",
               f"{d}, {key}: % of mean per tenfold")
        if M == "P_speed":
            add_ci(f"real{p}", r.real_slope, r.real_slope_lo, r.real_slope_hi, 4, "m/s per tenfold (real)",
                   f"{d}, {key}: slope in real units (/common-shift constant, its uncertainty carried)")
            add_ci(f"realPct{p}", r.real_pct, r.real_pct_lo, r.real_pct_hi, 2, "% per tenfold (real)",
                   f"{d}, {key}: real % per tenfold")
            add_ci(f"beta{p}", r.beta_lin, r.beta_lo, r.beta_hi, 4, "", f"{d}, {key}: scaling exponent (real units)")
            add_ci(f"share{p}", 100 * r.share, 100 * r.share_lo, 100 * r.share_hi, 1, "% of classic",
                   f"{d}, {key}: share of classic")
            add(f"shareUp{p}", 100 * r.share_up95, 1, "% of classic", f"{d}, {key}: one-sided 95 % upper bound, "
                f"share of classic")
            add(f"mde{p}", 100 * r.mde80_share, 1, "% of classic", f"{d}, {key}: detectable slope (80 % power), "
                f"share of classic")
            add(f"shareBett{p}", 100 * r.share_bettencourt, 1, "% of Bettencourt exponent",
                f"{d}, {key}: exponent / 0.09")
            for sk, sn in SENSN.items():         # calibration sensitivity of the share
                add_ci(f"shareSens{sn}{p}", 100 * r[f"sens_{sk}_share"], 100 * r[f"sens_{sk}_share_lo"],
                       100 * r[f"sens_{sk}_share_hi"], 1, "% of classic",
                       f"{d}, {key}: share of classic, constant {sk}")
            for ck, cn in (("waymo", "Waymo"), ("av2", "AvTwo")):     # calibration-dataset sensitivity
                if ck == "waymo":
                    add_ci(f"realPct{p}Cal{cn}", r[f"real_pct_{ck}"], r[f"real_pct_{ck}_lo"], r[f"real_pct_{ck}_hi"],
                           2, "% per tenfold (real)", f"{d}, {key}: real % per tenfold, AD of {cn} alone")
                    add_ci(f"beta{p}Cal{cn}", r[f"beta_{ck}"], r[f"beta_{ck}_lo"], r[f"beta_{ck}_hi"], 4, "",
                           f"{d}, {key}: exponent, AD of {cn} alone")
                    add_ci(f"share{p}Cal{cn}", 100 * r[f"share_{ck}"], 100 * r[f"share_{ck}_lo"],
                           100 * r[f"share_{ck}_hi"], 1, "% of classic",
                           f"{d}, {key}: share of classic, AD of {cn} alone")
                    add(f"shareUp{p}Cal{cn}", 100 * r[f"share_{ck}_up95"], 1, "% of classic",
                        f"{d}, {key}: upper 95 %, AD of {cn} alone")
                else:
                    # intervals = slope's sampling interval, AD fixed at the Argoverse 2 point value (new macros;
                    # the point-only macros below are kept unchanged in name)
                    add_ci(f"realPct{p}Cal{cn}Fixed", r[f"real_pct_{ck}"], r[f"real_pct_{ck}_lo"],
                           r[f"real_pct_{ck}_hi"], 2, "% per tenfold (real)",
                           f"{d}, {key}: real % per tenfold, AD of {cn} alone fixed at its point")
                    add_ci(f"beta{p}Cal{cn}Fixed", r[f"beta_{ck}"], r[f"beta_{ck}_lo"], r[f"beta_{ck}_hi"], 4, "",
                           f"{d}, {key}: exponent, AD of {cn} alone fixed at its point")
                    add_ci(f"share{p}Cal{cn}Fixed", 100 * r[f"share_{ck}"], 100 * r[f"share_{ck}_lo"],
                           100 * r[f"share_{ck}_hi"], 1, "% of classic",
                           f"{d}, {key}: share of classic, AD of {cn} alone fixed at its point")
                    add(f"shareUp{p}Cal{cn}Fixed", 100 * r[f"share_{ck}_up95"], 1, "% of classic",
                        f"{d}, {key}: upper 95 % (slope only), AD of {cn} alone fixed")
                    add(f"realPct{p}Cal{cn}", r[f"real_pct_{ck}"], 2, "% per tenfold (real)",
                        f"{d}, {key}: real % per tenfold, AD of {cn} alone (point only: its CI reaches zero)",
                        sign=True)
                    add(f"beta{p}Cal{cn}", r[f"beta_{ck}"], 4, "", f"{d}, {key}: exponent, AD of {cn} alone "
                        f"(point only)", sign=True)
                    add(f"share{p}Cal{cn}", 100 * r[f"share_{ck}"], 1, "% of classic",
                        f"{d}, {key}: share of classic, AD of {cn} alone (point only)", sign=True)
        else:
            add_ci(f"beta{p}", r.beta, r.beta_lo, r.beta_hi, 4, "",
                   f"{d}, {key}: scaling exponent (log10 SF on log10 pop)")
            for tag, nm in (("lit", "Lit"), ("lidar", "Lidar")):
                add_ci(f"share{nm}{p}", 100 * r[f"share_{tag}"], 100 * r[f"share_{tag}_lo"],
                       100 * r[f"share_{tag}_hi"], 1, "% of classic",
                       f"{d}, {key}: share of classic in speed terms (elasticity {tag})")
                add(f"shareUp{nm}{p}", 100 * r[f"share_{tag}_up95"], 1, "% of classic",
                    f"{d}, {key}: upper 95 % (one-sided), elasticity {tag}")
                add(f"speedPct{nm}{p}", r[f"speed_pct_{tag}"], 2, "% per tenfold (speed terms)",
                    f"{d}, {key}: % per tenfold in speed terms, elasticity {tag}", sign=True)
    # controls
    ct = m["controls"]
    for key, nm in (("crowding_video_fe", "Crowd"), ("crowding_locality_fe", "CrowdLoc"),
                    ("companion_video_fe", "Comp"), ("companion_vs_alone", "CompAlone")):
        if key not in ct:
            continue
        c = ct[key]
        add_ci(f"ctl{nm}{t}", c["b"], c["lo"], c["hi"], 3, f"{u}", f"{d}: control {key}, as estimated")
        add_ci(f"ctl{nm}{t}Pct", c["pct"], c["pct_lo"], c["pct_hi"], 1, "% of mean", f"{d}: control {key}, % of mean")
        add(f"ctl{nm}{t}P", c["p_one_sided"], 4, "", f"{d}: control {key}, one-sided p",
            text=("<0.0001" if c["p_one_sided"] < 1e-4 else f"{c['p_one_sided']:.4f}"))
        add(f"ctl{nm}{t}N", c["n"], 0, "tracks", f"{d}: control {key}, tracks contributing")
        if M == "P_speed":
            add_ci(f"ctl{nm}{t}RealPct", c["real_pct"], c["real_pct_lo"], c["real_pct_hi"], 1, "% of mean (real)",
                   f"{d}: control {key}, real % (constant: {c['constant']})")
    if "companion_share" in ct:
        add(f"compShare{t}", 100 * ct["companion_share"], 1, "%",
            f"{d}: share of tracks with a companion (primary rule)")

# ------------------------------------------------------------------------- agreement
ag = R["agreement"]
for lab, nm in (("crossers", "Cross"), ("footpath", "Foot")):
    a = ag[lab]
    add_ci(f"agreeR{nm}", a["r"], a["lo"], a["hi"], 2, "", f"r of locality means, speed P vs step frequency v2 {lab}",
           sign=False)
    add_ci(f"agreeRc{nm}", a["r_corrected"], a["rc_lo"], a["rc_hi"], 2, "", "same, corrected for reliability",
           sign=False)
    add(f"agreeN{nm}", a["n"], 0, "localities", f"localities in the agreement, {lab}")
add("agreeCrossFoot", ag["crossers_vs_footpath"]["pearson"], 2, "", "r, step frequency crossers vs footpath",
    "inputs/step_frequency/analysis_v2.json")
add("agreeCrossFootN", ag["crossers_vs_footpath"]["n"], 0, "localities", "localities, crossers vs footpath",
    "inputs/step_frequency/analysis_v2.json")

# ------------------------------------------------------------------------- wealth (descriptive)
W = R["wealth"]
for key, nm in (("v2 crossers|1 alone", "SfCross"), ("v2 footpath|1 alone", "SfFoot"), ("speed P|1 alone", "Speed"),
                ("v2 crossers|9 all of 2a, 3-7", "SfCrossAll"), ("v2 footpath|9 all of 2a, 3-7", "SfFootAll"),
                ("speed P|9 all of 2a, 3-7", "SpeedAll")):
    w = W[key]
    if key.startswith("speed P|"):     # real units (common-shift constant); as estimated under ...PctEst
        add_ci(f"gdp{nm}Pct", w["real_pct"], w["real_pct_lo"], w["real_pct_hi"], 1,
               "% per tenfold GDP per head (real)", f"wealth row {key}, real units (/common-shift constant, draws)",
               R["wealth_source"])
        add_ci(f"gdp{nm}PctEst", w["pct"], w["pct_lo"], w["pct_hi"], 1, "% per tenfold GDP per head (as estimated)",
               f"wealth row {key}, as estimated", R["wealth_source"])
        continue
    add_ci(f"gdp{nm}Pct", w["pct"], w["pct_lo"], w["pct_hi"], 1, "% per tenfold GDP per head", f"wealth row {key}",
           R["wealth_source"])
for key, nm in (("v2 crossers|10 country means, unweighted", "SfCross"), ("v2 footpath|10 country means, unweighted",
                                                                          "SfFoot"),
                ("speed P|10 country means, unweighted", "Speed")):
    add(f"gdpRho{nm}", W[key]["spearman"], 2, "", f"Spearman of country means with log GDP, {key}", R["wealth_source"])

M_ = pd.DataFrame(MAC)
assert M_.macro.is_unique, M_[M_.macro.duplicated()]
with open(BUILD / "numbers.tex", "w") as f:
    f.write("% Generated by build/numbers_main.py from output/results_main.json. Do not edit by hand.\n")
    for r in M_.itertuples():
        f.write(f"\\newcommand{{{r.macro}}}{{{tex(r.formatted)}}}\n")
M_.to_csv(BUILD / "numbers.csv", index=False)
print(len(M_), "macros")


# ------------------------------------------------------------------------- main table
def f2(v, nd=2, sign=True):
    return num(v, nd, sign).replace("-", "$-$")


def ci(v, lo, hi, nd=2, sign=True):
    return f"{f2(v, nd, sign)} [{f2(lo, nd, sign)}, {f2(hi, nd, sign)}]"


lines = [r"% Generated by build/numbers_main.py; do not edit.", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r" & & & \multicolumn{1}{c}{Slope} & \multicolumn{1}{c}{Scaling} & \multicolumn{2}{c}{Share of the classic "
         r"relation (\%)} \\", r"\cmidrule(lr){6-7}", r"Measure & Population, model & $n$ (countries) "
         r"& \multicolumn{1}{c}{\% per tenfold} & \multicolumn{1}{c}{exponent "
         r"$\beta$} & \multicolumn{1}{c}{$\varepsilon$ literature} & \multicolumn{1}{c}{$\varepsilon$ lidar} \\",
         r"\midrule"]
LAB = {"pooled_ghsl": "GHSL, pooled", "pooled_map": "Mapping, pooled", "within_ghsl": "GHSL, within country",
       "within_map": "Mapping, within country", "gdp_ghsl": "GHSL, with GDP per head",
       "gdp_map": "Mapping, with GDP per head"}
MLAB = {"P_speed": "Crossing speed$^{a}$", "sf_v2_crossers": "Step frequency, crossers",
        "sf_v2_footpath": "Step frequency, footpaths"}
for i, M in enumerate(MT):
    if i:
        lines.append(r"\addlinespace")
    for j, key in enumerate(ST):
        r = ROWS[(ROWS.measure == M) & (ROWS.spec == key)].iloc[0]
        first = MLAB[M] if j == 0 else ""
        n = f"{int(r.n_localities)} ({int(r.n_countries)})"
        if M == "P_speed":
            pct = ci(r.real_pct, r.real_pct_lo, r.real_pct_hi)
            beta = ci(r.beta_lin, r.beta_lo, r.beta_hi, 4)
            sh = r"\multicolumn{2}{c}{" + ci(100 * r.share, 100 * r.share_lo, 100 * r.share_hi, 1) + "}"
        else:
            pct = ci(r.pct, r.pct_lo, r.pct_hi)
            beta = ci(r.beta, r.beta_lo, r.beta_hi, 4)
            sh = ci(100 * r.share_lit, 100 * r.share_lit_lo, 100 * r.share_lit_hi, 1) + " & " + \
                ci(100 * r.share_lidar, 100 * r.share_lidar_lo, 100 * r.share_lidar_hi, 1)
        lines.append(f"{first} & {LAB[key]} & {n} & {pct} & {beta} & {sh} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(BUILD / "tables").mkdir(exist_ok=True)
(BUILD / "tables" / "city_size.tex").write_text("\n".join(lines) + "\n")
note = (f"% Notes for the caption (generated): OLS on locality means (>= 50 tracks), 95 % CI clustered by country. "
        f"(a) Speed in real units: as-estimated slope / common-shift constant "
        f"{cs['value']:.3f} [{cs['ci95'][0]:.3f}, {cs['ci95'][1]:.3f}] (lidar average derivative "
        f"{R['calibration']['average_derivative']:.3f} x transfer factor {cs['transfer_common']['value']:.3f}: "
        f"the model's response to a change shared by every pedestrian of a segment on the dashcam tracks / its "
        f"response to a change of one track on the lidar tracks), "
        f"its uncertainty carried. Exponent of speed = slope / (constant x mean x ln 10). Share = exponent "
        f"in speed terms / classic exponent {R['classic_beta_at_mean']:.3f} (0.262 m/s per tenfold at the "
        f"mean speed). Step frequency in speed terms x elasticity: literature {R['literature']['eps_lit']:.2f} "
        f"(Collins and Kuo 2013), lidar (Waymo + Argoverse 2, "
        f"{R['lidar_elasticity']['n']} tracks) {R['lidar_elasticity']['eps_reverse']:.2f} "
        f"[{R['lidar_elasticity']['eps_reverse_ci'][0]:.2f}, {R['lidar_elasticity']['eps_reverse_ci'][1]:.2f}]. "
        f"AD from {R['calibration']['n_tracks']} lidar tracks (Waymo {R['calibration']['n_tracks_waymo']}, "
        f"Argoverse 2 {R['calibration']['n_tracks_av2']}).\n")
(BUILD / "tables" / "city_size_note.tex").write_text(note)
print("\n".join(lines))

# ------------------------------------------------------------------------- table of the calibration sensitivity
# share of the classic relation [95 % CI] of the six speed specifications under six conversion constants
cb = R["calibration"]["by_dataset"]
ALT = cs["alternatives"]
COLS = [("primary", "Primary", cs["value"]), ("lidarratio", "Lidar ratio only", ALT["lidar_ratio"]["value"]),
        ("dashcam", "Dashcam response alone", ALT["dashcam"]["value"]),
        ("roadrule", "Road-rule picks", ALT["roadrule"]["value"]),
        ("waymo", "Waymo alone", ALT["waymo"]["value"]),
        ("av2", "Argoverse 2 alone$^{b}$", ALT["av2"]["value"]),
        ("nocorr", "No correction", cal["average_derivative"])]
lines = [r"% Generated by build/numbers_main.py; do not edit.", r"\begin{tabular}{l" + "r" * (1 + len(COLS)) + "}",
         r"\toprule", r" & & \multicolumn{" + str(len(COLS)) + r"}{c}{Share of the classic relation "
         r"(\%), by conversion constant$^{a}$} \\", r"\cmidrule(lr){3-" + str(2 + len(COLS)) + "}",
         r"Population, model & $n$ & " + " & ".join(c[1] for c in COLS) + r" \\",
         r" & & " + " & ".join(f"{c[2]:.3f}" for c in COLS) + r" \\", r"\midrule"]
for key in ST:
    r = ROWS[(ROWS.measure == "P_speed") & (ROWS.spec == key)].iloc[0]
    assert abs(r["sens_primary_share"] - r.share) < 1e-12
    cells = [ci(100 * r[f"sens_{k}_share"], 100 * r[f"sens_{k}_share_lo"], 100 * r[f"sens_{k}_share_hi"], 1) for k, _,
             _ in COLS]
    lines.append(f"{LAB[key]} & {int(r.n_localities)} ({int(r.n_countries)}) & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(BUILD / "tables" / "city_size_calibration.tex").write_text("\n".join(lines) + "\n")
(BUILD / "tables" / "city_size_calibration_note.tex").write_text(f"% Notes for the caption (generated): (a) Crossing "
                                                                 f"speed, share of the classic relation (exponent "
                                                                 f"in real units / "
                                                                 f"classic exponent at our mean speed), "
                                                                 f"95 % CI of the "
                                                                 f"slope clustered by country with the constant's "
                                                                 f"uncertainty " f"carried as a log-normal matched "
                                                                 f"to its CI. Constants: primary = pooled "
                                                                 f"lidar average derivative x (the model's "
                                                                 f"response to a change shared by every pedestrian "
                                                                 f"of the segment on the dashcam tracks / its "
                                                                 f"response to a change of "
                                                                 f"one track on the lidar tracks), {cs['value']:.3f} "
                                                                 f"[{cs['ci95'][0]:.3f}, {cs['ci95'][1]:.3f}]; "
                                                                 f"lidar ratio only = "
                                                                 f"pooled average derivative x common/solo response "
                                                                 f"ratio on the lidar tracks "
                                                                 f"{ALT['lidar_ratio']['value']:.3f} "
                                                                 f"[{ALT['lidar_ratio']['ci95'][0]:.3f}, "
                                                                 f"{ALT['lidar_ratio']['ci95'][1]:.3f}]; "
                                                                 f"dashcam response alone (no lidar anchor) "
                                                                 f"{ALT['dashcam']['value']:.3f} "
                                                                 f"[{ALT['dashcam']['ci95'][0]:.3f}, "
                                                                 f"{ALT['dashcam']['ci95'][1]:.3f}]; road-rule picks: "
                                                                 f"average derivative "
                                                                 f"of {cs['road_rule_ad']['n_tracks']} "
                                                                 f"Waymo road-rule "
                                                                 f"tracks x the same transfer factor "
                                                                 f"{ALT['roadrule']['value']:.3f} "
                                                                 f"[{ALT['roadrule']['ci95'][0]:.3f}, "
                                                                 f"{ALT['roadrule']['ci95'][1]:.3f}]; Waymo alone "
                                                                 f"(average derivative and solo response of the Waymo "
                                                                 f"tracks) {ALT['waymo']['value']:.3f} "
                                                                 f"[{ALT['waymo']['ci95'][0]:.3f}, "
                                                                 f"{ALT['waymo']['ci95'][1]:.3f}] "
                                                                 f"({cb['waymo']['n_tracks']} "
                                                                 f"tracks); no correction = " f"pooled average "
                                                                 f"derivative {cal['average_derivative']:.3f} "
                                                                 f"[{cal['ci95'][0]:.3f}, {cal['ci95'][1]:.3f}]. "
                                                                 f"(b) Argoverse 2 alone {ALT['av2']['value']:.3f} "
                                                                 f"({cb['av2']['n_tracks']} tracks): its "
                                                                 f"CI reaches zero, so "
                                                                 f"the constant is fixed at its point value and "
                                                                 f"only the slope's sampling interval is carried.\n")
print("\n".join(lines))

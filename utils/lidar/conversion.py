"""The constants that convert differences in estimated speed to real ones, with their draws: the one place where the
speed calibration is set.

The calibration's average derivative (AD) is the response of the model's mean speed estimate to a uniform shift of the
true (lidar) speed, binned definition: OLS slopes of estimate on lidar speed in the reference bins < 1.0, 1.0-1.8,
> 1.8 m/s, weighted by the bins' shares.

Waymo (193 out-of-sample tracks) and Argoverse 2 (30 tracks, primary window population) are pooled; AD and its 95 % CI
come from 2,000 log/recording bootstrap resamples (results/full_run/lidar/av2_tests.json, key "pooled"). The choice to
pool was fixed before the Argoverse 2 result existed. The datasets agree (CIs overlap); Argoverse 2 alone is
underpowered. Per-dataset values (sensitivity columns) come from the same bootstrap procedure
(tools/full_run/lidar/av2_tests.py). The Argoverse 2 CI reaches zero, so no log-normal can be matched: its values carry
only the slope's sampling interval with the derivative fixed at its point value. The uncertainty of AD is carried as a
log-normal matched to the CI.
"""
import numpy as np

from utils.city_size.sources import save_json

DRAWS = 200_000   # draws of a slope and of the constant behind every interval in real units


def lognormal(lo, hi):
    if lo is None or lo <= 0:
        return None, None
    return (np.log(lo) + np.log(hi)) / 2, (np.log(hi) - np.log(lo)) / 3.92


def conversion_constants(src):
    """The constants that turn differences in the speed estimate into real ones, from the lidar and dashcam tests."""
    wc = src.json("lidar/waymo_calibration.json")["average_derivative"]["frozen_model_oos"]
    tests = src.json("lidar/av2_tests.json")
    prim = [r for r in tests["rows"] if r["row"] == "window (primary)"][0]
    pool = tests["pooled"]
    assert pool["n"] == wc["n"] + prim["n"], (pool["n"], wc["n"], prim["n"])
    assert abs(tests["waymo"]["AD"] - wc["point"]["avg_derivative"]) < 1e-9

    by = {}
    for key, ad, ci, n, where, extra in (("waymo", tests["waymo"]["AD"], tests["waymo"]["AD_ci"], tests["waymo"]["n"],
                                          "results/full_run/lidar/av2_tests.json : waymo (point "
                                          "= average_derivative.frozen_model_oos of waymo_calibration.json)",
                                          {"ci95_waymo_calibration": wc["ci95"]["avg_derivative"],
                                           "r": tests["waymo"]["r"]}), ("av2", prim["AD"], prim["AD_ci"], prim["n"],
                                                                        "results/full_run/lidar/av2_tests.json "
                                                                        ": rows['window (primary)']",
                                                                        {"r": prim["r"], "logs": None}),
                                         ("pooled", pool["AD"], pool["AD_ci"], pool["n"],
                                          "results/full_run/lidar/av2_tests.json : pooled", {"r": pool["r"]})):
        mu, sg = lognormal(*ci)
        by[key] = {"average_derivative": ad, "ci95": list(ci), "n_tracks": n, "lognormal_mu": mu,
                   "lognormal_sigma": sg, "source": where, **extra}
    by["av2"].pop("logs")
    by["av2"]["note"] = ("CI reaches zero: no log-normal; conversions carry the slope's sampling interval with "
                         "AD fixed at its point value")
    assert tests["waymo"]["n"] == wc["n"]

    p = by["pooled"]
    cal = {
        "average_derivative": p["average_derivative"],
        "ci95": p["ci95"],
        "n_tracks": p["n_tracks"],
        "n_tracks_waymo": by["waymo"]["n_tracks"],
        "n_tracks_av2": by["av2"]["n_tracks"],
        "lognormal_mu": p["lognormal_mu"],
        "lognormal_sigma": p["lognormal_sigma"],
        "draws": DRAWS,
        "definition": "binned average derivative of the model estimate on lidar speed (bins <1.0, 1.0-1.8, >1.8 m/s), "
                      "out-of-sample Waymo tracks and Argoverse 2 primary-window tracks pooled; CI by log/recording "
                      "bootstrap (2,000)",
        "source": p["source"] + " (script tools/full_run/lidar/av2_tests.py)",
        "dataset": "Waymo Open (193) + Argoverse 2 (30), pooled",
        "uncertainty_model": "log-normal matched to the 95 % CI; independent of the slope's sampling error",
        "by_dataset": by,
    }
    # ------------------------------------------------------------------ common-shift constant
    # Differences BETWEEN localities (or videos) in crossing speed are divided by the common-shift constant: the
    # average
    # derivative x the ratio of the model's response to a speed change shared by every pedestrian of a video (context
    # recomputed) to its response to a change of one track (solo). First the lidar-only version from one joint
    # recording
    # bootstrap (tools/full_run/lidar/lidar_response.py, key lidar.pooled.AD_times_ratio_common_over_solo); below it is
    # replaced
    # by the version with the responses measured on the dashcam tracks and kept as a sensitivity.
    resp = src.json("lidar/lidar_response.json")
    t2 = resp["lidar"]
    S_RESP = "results/full_run/lidar/lidar_response.json"

    def ent(value, ci, where, **extra):
        mu, sg = lognormal(*ci)
        return {"value": value, "ci95": list(ci), "lognormal_mu": mu, "lognormal_sigma": sg, "source": where, **extra}

    for k_, ck_ in (("pooled", "pooled"), ("waymo", "waymo"), ("av2", "av2")):   # same AD as the calibration's
        assert abs(t2[k_]["point"]["AD_binned_recorded"] - by[ck_]["average_derivative"]) < 1e-12, k_
        assert t2[k_]["point"]["n"] == by[ck_]["n_tracks"], k_
    P_L, C_L = t2["pooled"]["point"], t2["pooled"]["ci95"]
    oos = t2["truly_out_of_sample_waymo_validation_plus_av2"]
    rr = resp["road_rule"]["whole_track_oos_all"]
    common = ent(P_L["AD_times_ratio_common_over_solo"], C_L["AD_times_ratio_common_over_solo"],
                 S_RESP + " : lidar.pooled.AD_times_ratio_common_over_solo", n_tracks=P_L["n"],
                 recordings=P_L["recordings"], definition="pooled average derivative x (response of the mean estimate "
                 "to a common x0.95/x1.05 shift of " "every pedestrian of the video, context recomputed) "
                 "/ (response to the same shift of the "
                 "analysed track alone); one joint recording bootstrap (2,000)")
    common["ratio"] = ent(P_L["ratio_common_over_solo"], C_L["ratio_common_over_solo"],
                          S_RESP + " : lidar.pooled.ratio_common_over_solo")
    common["elasticity_common"] = ent(P_L["E_c_0.95_1.05"], C_L["E_c_0.95_1.05"],
                                      S_RESP + " : lidar.pooled.E_c_0.95_1.05")
    common["elasticity_solo"] = ent(P_L["E_solo_c_0.95_1.05"], C_L["E_solo_c_0.95_1.05"],
                                    S_RESP + " : lidar.pooled.E_solo_c_0.95_1.05")
    common["direct_derivative"] = ent(P_L["D_mult_c_0.95_1.05"], C_L["D_mult_c_0.95_1.05"],
                                      S_RESP + " : lidar.pooled.D_mult_c_0.95_1.05 (m/s of mean estimate per "
                                      "m/s, common shift)")
    common["ratio_out_of_sample"] = ent(
        oos["point"]["ratio_common_over_solo"], oos["ci95"]["ratio_common_over_solo"],
        S_RESP + " : lidar.truly_out_of_sample_waymo_validation_plus_av2.ratio_common_over_solo",
        n_tracks=oos["point"]["n"])
    common["road_rule_ad"] = ent(rr["point"]["AD_binned"], rr["ci95"]["AD_binned"],
                                 S_RESP + " : road_rule.whole_track_oos_all.AD_binned", n_tracks=rr["n"],
                                 recordings=rr["recordings"], note=resp["road_rule_note"])
    for k_ in ("waymo", "av2"):
        common[f"{k_}_ad_times_ratio"] = ent(t2[k_]["point"]["AD_times_ratio_common_over_solo"],
                                             t2[k_]["ci95"]["AD_times_ratio_common_over_solo"],
                                             S_RESP + f" : lidar.{k_}.AD_times_ratio_common_over_solo",
                                             ratio=t2[k_]["point"]["ratio_common_over_solo"],
                                             ratio_ci95=t2[k_]["ci95"]["ratio_common_over_solo"])
    # Road-rule picks as base: road-rule AD x pooled ratio. The two come from different bootstraps, so the product's
    # uncertainty is the product of the two independent log-normals (main_results.py draws them).
    common["road_rule_times_ratio"] = {"value": rr["point"]["AD_binned"] * P_L["ratio_common_over_solo"],
                                       "factors": ["road_rule_ad", "ratio"],
                                       "note": "road-rule AD x pooled ratio; independent log-normals multiplied"}
    # ------------------------------------------------------------------ dashcam transfer
    # The model responds less on dashcam tracks than on lidar tracks, so for dashcam data the constants are the lidar
    # average derivative times a transfer factor = the model's response on the dashcam tracks / its solo response
    # on the
    # lidar tracks (same x0.95/x1.05 perturbation of lateral motion):
    #   between segments (localities, countries, crowding, wealth): kappa_common = AD_L x E_common_X / E_solo_L
    #   within a segment (companion contrasts):                       kappa_solo   = AD_L x E_solo_X / E_solo_L
    # Uncertainty: joint lidar bootstrap of AD_L / E_solo_L x independent video bootstrap of the dashcam responses
    # (tools/full_run/lidar/conversion_constants.py); carried as a log-normal matched to the 95 % CI.
    # The lidar-only version (AD_L x E_c_L / E_solo_L) is kept as "lidar_ratio"; the lidar entries above are unchanged.
    S_CC = "results/full_run/lidar/conversion_constants.json"
    cc = src.json("lidar/conversion_constants.json")
    kc = cc["constants"]
    assert abs(cc["lidar"]["pooled"]["AD"] - p["average_derivative"]) < 1e-12
    assert abs(kc["lidar_ratio"]["value"] - P_L["AD_times_ratio_common_over_solo"]) < 1e-12
    common["lidar_ratio"] = {k_: common[k_] for k_ in ("value", "ci95", "lognormal_mu", "lognormal_sigma", "source",
                                                       "definition")}
    common["lidar_ratio"]["ci95_second_bootstrap"] = kc["lidar_ratio"]["ci95"]
    common.update(ent(kc["common"]["value"], kc["common"]["ci95"], S_CC + " : constants.common"))
    common["definition"] = ("between segments, dashcam: AD_L x E_common_X / E_solo_L (pooled lidar average "
                            "derivative x the model's response to a x0.95/x1.05 change shared by every pedestrian "
                            "of the segment on the dashcam tracks / its response to the same change of one track on "
                            "the lidar tracks)")
    common["n_tracks_dashcam"] = cc["dashcam"]["tracks"]
    dc = cc["dashcam"]
    common["dashcam"] = {"tracks": dc["tracks"], "segments": dc["segments"], "videos": dc["videos"],
                         "localities": dc["localities"], "elasticity_common": ent(dc["E_common"], dc["E_common_ci95"],
                                                                                  S_CC + " : dashcam.E_common"),
                         "elasticity_solo": ent(dc["E_solo"], dc["E_solo_ci95"], S_CC + " : dashcam.E_solo"),
                         "ratio": ent(dc["ratio"], dc["ratio_ci95"], S_CC + " : dashcam.ratio"),
                         "elasticity_common_by_class": dc["E_common_by_class"]}
    common["transfer_common"] = ent(kc["transfer_common"]["value"], kc["transfer_common"]["ci95"],
                                    S_CC + " : constants.transfer_common")
    common["transfer_solo"] = ent(kc["transfer_solo"]["value"], kc["transfer_solo"]["ci95"],
                                  S_CC + " : constants.transfer_solo")
    # alternative constants of the sensitivity table, in the table's order (primary first; av2 point only)
    common["alternatives"] = {}
    for k_ in ("lidar_ratio", "dashcam", "roadrule", "waymo", "av2"):
        e_ = kc[k_]
        common["alternatives"][k_] = (ent(e_["value"], e_["ci95"], S_CC + f" : constants.{k_}",
                                          definition=e_["definition"]) if "ci95" in e_ else {"value": e_["value"],
                                                                                             "ci95": None,
                                                                                             "lognormal_mu": None,
                                                                                             "lognormal_sigma": None,
                                                                                             "definition": e_[
                                                                                                 "definition"],
                                                                                             "source": S_CC +
                                                                                             f" : constants.{k_}"})
    cal["common_shift"] = common
    cal["within_segment"] = ent(kc["solo"]["value"], kc["solo"]["ci95"], S_CC + " : constants.solo",
                                definition="within a segment, dashcam: AD_L x E_solo_X / E_solo_L (companion "
                                "contrasts)")
    return save_json(cal, src.output / "conversion_constants.json")

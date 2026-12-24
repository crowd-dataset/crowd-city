"""Values of utils/city_size/evidence.py: footpath walkers against lidar, the exact hold-out of the lidar validation,
like-with-like rows of the city-size relation, the conversion constant by city-size class and the share of valid
readings by city size."""

MEASURE_TAG = {"P_speed": "Speed", "sf_v2_crossers": "SfCross", "sf_v2_footpath": "SfFoot"}
MEASURE_WORDS = {"P_speed": "crossing speed", "sf_v2_crossers": "step frequency of crossers",
                 "sf_v2_footpath": "step frequency of footpath pedestrians"}
ROW_TAG = {"pooled_ghsl": "PooledGhsl", "pooled_map": "PooledMap", "within_ghsl": "WithinGhsl",
           "within_map": "WithinMap", "gdp_ghsl": "GdpGhsl", "gdp_map": "GdpMap", "pooled_fua": "PooledFua",
           "within_fua": "WithinFua", "gdp_fua": "GdpFua"}
ROW_WORDS = {"pooled_ghsl": "pooled, urban-centre population", "pooled_map": "pooled, listed population",
             "within_ghsl": "within country, urban-centre population",
             "within_map": "within country, listed population",
             "gdp_ghsl": "with GDP per head, urban-centre population",
             "gdp_map": "with GDP per head, listed population",
             "pooled_fua": "pooled, functional-urban-area population",
             "within_fua": "within country, functional-urban-area population",
             "gdp_fua": "with GDP per head, functional-urban-area population"}
CLASS_TAG = {"<0.1 M": "Below", "0.1-0.3 M": "Tenth", "0.3-1 M": "Third", "1-3 M": "One", "3-10 M": "Three",
             ">10 M": "Ten"}


def add_evidence_values(src, values, res):
    source = "this run's analysis of the stored tables"

    def add(name, value, nd, desc, unit=""):
        values.add(name, value, nd, unit, desc, source, False, None)

    def add_ci(name, entry, nd, desc, unit="", scale=1.0):
        values.add_interval(name, scale * entry["value"], scale * entry["ci95"][0], scale * entry["ci95"][1], nd,
                            unit, desc, source, True)

    # ---------------------------------------------------------------- footpath walkers against lidar
    f = res["footpath_lidar"]
    c, d = f["counts"], f["decisions"]
    values.topic = "Footpath walkers against lidar (Waymo and Argoverse 2)"
    add("fpValid", c["footpath_valid"], 0, "footpath walkers matched to lidar with a valid step frequency", "tracks")
    add("fpValidWaymo", c["footpath_valid_waymo"], 0, "of these on Waymo", "tracks")
    add("fpValidAv", c["footpath_valid_av2"], 0, "of these on Argoverse 2", "tracks")
    add("fpRecordings", c["footpath_recordings"], 0, "recordings with such walkers", "recordings")
    add("fpMatched", c["footpath_matched"], 0, "footpath walkers matched to lidar (any reading)", "tracks")
    add("fpOutOfRange", c["footpath_out_of_range"], 0, "valid footpath walkers outside lidar 0.10-3.50 m/s", "tracks")
    add("fpLidarCrossing", c["footpath_lidar_crossing"], 0,
        "valid footpath walkers labelled as crossing in the lidar labels", "tracks")
    add("fpCrossers", c["crossers_valid"], 0, "validation crossers with a valid step frequency", "tracks")
    add_ci("fpRhoPooled", f["rho_pooled"], 2, "Spearman of step frequency and lidar speed, footpath walkers, pooled")
    add_ci("fpRhoWaymo", f["rho_waymo"], 2, "the same, Waymo")
    add_ci("fpRhoAv", f["rho_av2"], 2, "the same, Argoverse 2")
    add_ci("fpRhoNotLidarCrossing", f["rho_pooled_not_lidar_crossing"], 2,
           "the same, pooled, without walkers that the lidar labels as crossing")
    add_ci("fpEpsPerson", f["eps_between_person"], 2,
           "between-person elasticity of speed to step frequency, footpath walkers (1 / slope of ln f on ln v)")
    add_ci("fpSlopeFonV", f["slope_lnf_on_lnv"], 3, "slope of ln step frequency on ln lidar speed, footpath walkers")
    add_ci("fpEpsGroup", f["eps_between_group"], 2,
           "between-recording elasticity: slope of mean ln speed on mean ln step frequency, weighted")
    add("fpGroupRecordings", c["group_recordings"], 0, "recordings with at least 3 walkers in that slope",
        "recordings")
    add_ci("fpMeanRatio", f["mean_ratio"], 3, "mean lidar speed, crossers over footpath walkers (valid readings)")
    add_ci("fpSdRatio", f["sd_log_ratio"], 3, "SD of ln lidar speed, crossers over footpath walkers (valid readings)")
    add_ci("fpMeanRatioFast", f["mean_ratio_secondary"], 3,
           "mean lidar speed, crossers over footpath walkers, all matched tracks at >= 0.5 m/s")
    add_ci("fpSdRatioFast", f["sd_log_ratio_secondary"], 3, "SD of ln lidar speed, the same tracks")
    add("fpMeanLidarFoot", c["mean_lidar_footpath"], 2, "mean lidar speed of valid footpath walkers", "m/s")
    add("fpMeanLidarCross", c["mean_lidar_crossers"], 2, "mean lidar speed of valid crossers", "m/s")
    add("fpUnderpowered", int(d["underpowered"]), 0, "fewer than 100 valid footpath walkers (1 yes, 0 no)")
    add("fpTracksSpeed", int(d["tracks_walking_speed"]), 0,
        "step frequency tracks walking speed for footpath walkers: lower limit above 0.2 (1 yes, 0 no)")
    add("fpCompresses", int(d["crossing_compresses"]), 0,
        "crossing compresses speed differences: SD ratio upper limit below 1 (1 yes, 0 no)")
    add("fpGroupOutside", int(d["group_elasticity_outside_2p17_3p40"]), 0,
        "between-recording elasticity interval wholly outside 2.17-3.40 (1 yes, 0 no)")

    # ---------------------------------------------------------------- hold-out
    h = res["holdout"]
    values.topic = "Exact hold-out of the lidar validation of the speed estimate"
    for key, tag, words in (("development", "Dev", "development (Waymo training, cross-validated)"),
                            ("waymo_validation", "WaymoVal", "Waymo validation recordings"),
                            ("argoverse2", "Av", "Argoverse 2"),
                            ("never_used", "Never", "tracks never used in any fit or selection"),
                            ("all", "All", "all tracks")):
        r = h[key]
        add(f"hold{tag}N", r["n"], 0, f"{words}: pedestrians", "tracks")
        add(f"hold{tag}Rec", r["recordings"], 0, f"{words}: recordings", "recordings")
        add_ci(f"hold{tag}R", r["r"], 2, f"{words}: correlation of estimate and lidar speed")
        add_ci(f"hold{tag}Ad", r["ad"], 2, f"{words}: average derivative")
        add_ci(f"hold{tag}Bias", r["mean_error"], 3, f"{words}: mean error (estimate minus lidar)", "m/s")
    s = h["step_frequency"]
    add("holdSfChoice", s["choice_tracks_valid"], 0,
        "Waymo crossers with a valid step frequency, used to choose definition v2", "tracks")
    values.add_interval("holdSfAvRho", s["not_used_av2_crossers"]["rho"], *s["not_used_av2_crossers"]["ci95"], 2, "",
                        "Spearman of step frequency and lidar speed, Argoverse 2 crossers (not used for the choice)",
                        source, True)
    add("holdSfAvN", s["not_used_av2_crossers"]["n"], 0, "Argoverse 2 crossers with a valid step frequency", "tracks")

    # ---------------------------------------------------------------- like-with-like rows
    w = res["like_with_like"]
    values.topic = "Like-with-like rows of the city-size relation"

    def add_rows(prefix, words, rows, M):
        for key, r in rows.items():
            name = f"{prefix}{MEASURE_TAG[M]}{ROW_TAG[key]}"
            desc = f"{words}, {MEASURE_WORDS[M]}, {ROW_WORDS[key]}"
            add(name + "Loc", r["n_localities"], 0, f"{desc}: localities", "localities")
            add(name + "Tracks", r["n_tracks"], 0, f"{desc}: tracks", "tracks")
            shares = (("", "share"),) if M == "P_speed" else (("Lit", "share_lit"), ("Lidar", "share_lidar"))
            for tag, k in shares:
                which = f" ({k[6:]} elasticity)" if tag else ""
                values.add_interval(name + "Share" + tag, 100 * r[k], 100 * r[k + "_lo"], 100 * r[k + "_hi"], 0, "%",
                                    f"{desc}: share of the classic relation{which}", source, True)
            add(name + "Excl", int(r["excludes_classic"]), 0,
                f"{desc}: interval below 100 % of the classic relation (1 yes, 0 no)")
            add(name + "Half", int(r["below_half"]), 0, f"{desc}: interval below 50 % (1 yes, 0 no)")

    for M, b in w["busy"].items():
        add(f"busy{MEASURE_TAG[M]}Threshold", b["threshold_persons_per_min"], 1,
            f"busy streets, {MEASURE_WORDS[M]}: persons per minute at the top third of segments", "per min")
        add_rows("busy", "busy streets", b["rows"], M)
    a = w["alone_day"]
    add("aloneDayTracks", a["tracks"], 0, "footpath walkers alone by day", "tracks")
    add("aloneShare", 100 * a["share_alone"], 0, "share of footpath walkers with nobody near them", "%")
    add_rows("aloneDay", "footpath walkers alone by day", a["rows"], "sf_v2_footpath")
    if w["fua"]:
        add("fuaMatched", w["fua"]["matched_localities"], 0, "localities inside a functional urban area", "localities")
        for M in MEASURE_TAG:
            add_rows("fua", "functional urban areas", w["fua"][M]["rows"], M)

    # ---------------------------------------------------------------- constants by class, valid readings
    values.topic = "Conversion constant by city-size class and share of valid readings"
    for level, r in res["class_constants"].items():
        tag = CLASS_TAG[level]
        values.add_interval(f"classResponse{tag}", r["E_common"], r["lo"], r["hi"], 3, "",
                            f"dashcam common-shift response, class {level}", source, False)
        values.add_interval(f"classConstant{tag}", r["constant"], r["constant_lo"], r["constant_hi"], 3, "",
                            f"implied conversion constant, class {level}", source, False)
    for tag, words in (("speed", "crossings with a reliable speed"),
                       ("sf_crossers", "valid step frequencies of crossers"),
                       ("sf_footpath", "valid step frequencies of footpath pedestrians")):
        r = res["valid_shares"][tag]
        name = "validShare" + "".join(p.capitalize() for p in tag.split("_"))
        values.add_interval(name, r["slope_pp"], r["lo"], r["hi"], 2, "percentage points",
                            f"share of {words} per tenfold urban-centre population", source, True)
        add(name + "Mean", r["mean_share"], 1, f"mean share of {words} per locality", "%")
        add(name + "Loc", r["localities"], 0, f"localities in that slope ({words})", "localities")
    add_batch_two_values(values, res, source)


BIN_TAG = {"0-0.5": "BinA", "0.5-0.8": "BinB", "0.8-1.0": "BinC", "1.0-1.2": "BinD", "1.2-1.4": "BinE",
           "1.4-1.6": "BinF", "1.6-2.0": "BinG", ">2.0": "BinH"}
GROUP_WORDS = {"foot": "footpath walkers", "cross": "validation crossers"}
CONVERSION_TAG = {"all_speeds": "AllSpeeds", "all_speeds_footpath_value": "FootValue", "ordinary": "Ordinary",
                  "isotonic": "Isotonic"}
CONVERSION_WORDS = {"all_speeds": "all-speed elasticity of the group",
                    "all_speeds_footpath_value": "footpath all-speed elasticity for every row",
                    "ordinary": "elasticity of the group at 0.8-2.0 m/s",
                    "isotonic": "inverse isotonic response of the group"}


def add_batch_two_values(values, res, source):
    """Exploratory analyses defined after the first results of the footpath comparison."""
    def add(name, value, nd, desc, unit=""):
        values.add(name, value, nd, unit, desc, source, False, None)

    def add_ci(name, entry, nd, desc, unit="", scale=1.0):
        values.add_interval(name, scale * entry["value"], scale * entry["ci95"][0], scale * entry["ci95"][1], nd,
                            unit, desc, source, True)

    s = res["step_response"]
    values.topic = "Response of step frequency to walking speed, by speed range (exploratory)"
    for tag, words in GROUP_WORDS.items():
        T = "Foot" if tag == "foot" else "Cross"
        add(f"resp{T}N", s[f"{tag}_n"], 0, f"{words}: valid readings at lidar 0.10-3.50 m/s", "tracks")
        add(f"resp{T}NOrdinary", s[f"{tag}_n_ordinary"], 0, f"{words}: valid readings at 0.8-2.0 m/s", "tracks")
        add_ci(f"resp{T}SlopeAll", s[f"{tag}_slope_all"], 3, f"{words}: slope of ln f on ln v, 0.10-3.50 m/s")
        add_ci(f"resp{T}EpsAll", s[f"{tag}_eps_all"], 2, f"{words}: its inverse (elasticity), 0.10-3.50 m/s")
        add_ci(f"resp{T}SlopeOrdinary", s[f"{tag}_slope_ordinary"], 3, f"{words}: slope of ln f on ln v, 0.8-2.0 m/s")
        add_ci(f"resp{T}EpsOrdinary", s[f"{tag}_eps_ordinary"], 2, f"{words}: its inverse (elasticity), 0.8-2.0 m/s")
        add_ci(f"resp{T}R", s[f"{tag}_R"], 3,
               f"{words}: common-shift response of ln f to ln v from an isotonic fit (classic shift, x 1.197)")
        add_ci(f"resp{T}EpsIsotonic", s[f"{tag}_eps_isotonic"], 2, f"{words}: inverse of that response")
        add_ci(f"resp{T}AdLog", s[f"{tag}_ad_log"], 3, f"{words}: binned average derivative of ln f on ln v")
        add_ci(f"resp{T}ClassicRise", s[f"{tag}_classic_rise_pct"], 1,
               f"{words}: rise of step frequency per tenfold population implied by the classic relation", "%")
        for key, pct in s[f"{tag}_observed_pct"].items():
            add(f"resp{T}Observed{ROW_TAG[key]}", pct, 2,
                f"{words}: observed step frequency per tenfold population, city-size row {ROW_WORDS[key]}", "%")
        for name, b in s["bins"][tag].items():
            add(f"resp{T}{BIN_TAG[name]}N", b["n_matched"], 0, f"{words}, lidar {name} m/s: matched tracks", "tracks")
            add(f"resp{T}{BIN_TAG[name]}Valid", 100 * b["valid_share"], 0,
                f"{words}, lidar {name} m/s: share with a valid step frequency", "%")
            if b["n_valid"]:
                add(f"resp{T}{BIN_TAG[name]}Mean", b["mean_step_frequency"], 2,
                    f"{words}, lidar {name} m/s: mean step frequency of valid readings", "Hz")
        lg = s[f"{tag}_validity_logit"]
        values.add_interval(f"resp{T}ValidLogit", lg["slope"], lg["lo"], lg["hi"], 2, "",
                            f"{words}: logistic slope of validity on ln v at 0.8-2.0 m/s (clustered by recording)",
                            source, True)
    add_ci("respDiffOrdinary", s["diff_slope_ordinary"], 3,
           "slope of ln f on ln v at 0.8-2.0 m/s, footpath walkers minus crossers")

    values.topic = "Shares of the classic relation under alternative step-frequency conversions (exploratory)"
    for conv, c in res["conversions"].items():
        for tag, words in GROUP_WORDS.items():
            g = c[tag]
            T = f"conv{CONVERSION_TAG[conv]}{'Foot' if tag == 'foot' else 'Cross'}"
            rows = "footpath rows" if tag == "foot" else "crossers' rows"
            desc = f"{CONVERSION_WORDS[conv]}, {rows} (city-size and like-with-like)"
            add(T + "Eps", g["elasticity"], 2, f"{desc}: elasticity")
            add(T + "Min", 100 * g["min_share"], 0, f"{desc}: smallest share", "%")
            add(T + "Max", 100 * g["max_share"], 0, f"{desc}: largest share", "%")
            add(T + "MaxUpper", 100 * g["max_upper"], 0, f"{desc}: largest upper limit", "%")

    b = res["busy_streets"]
    values.topic = "Busy streets: speed model, thirds of crowding and crowding by city size (exploratory)"
    if "absolute" in b:
        for key, r in b["absolute"]["rows"].items():
            values.add_interval(f"busyAbs{ROW_TAG[key]}", r["share"], r["share_lo"], r["share_hi"], 0, "%",
                                f"busy streets, absolute speed model, {ROW_WORDS[key]}: share of the classic relation",
                                source, True)
        add("busyAbsExcludeZero", b["absolute"]["rows_excluding_zero"], 0,
            "busy streets, absolute speed model: rows whose interval excludes zero", "rows")
        add("busyRobust", int(b["absolute"]["robust"]), 0,
            "busy-street relation robust to the speed model: at least four of six rows exclude zero (1 yes, 0 no)")
    add("busyThirdLowCut", b["thirds"]["cuts"][0], 1, "persons per minute separating the lowest third of segments",
        "per min")
    add("busyThirdTopCut", b["thirds"]["cuts"][1], 1, "persons per minute separating the top third of segments",
        "per min")
    for third, rows in b["thirds"]["rows"].items():
        for key, r in rows.items():
            name = f"third{third.capitalize()}{ROW_TAG[key]}"
            values.add_interval(name, r["share"], r["share_lo"], r["share_hi"], 0, "%",
                                f"crossing speed, {third} third of persons per minute, {ROW_WORDS[key]}: share of "
                                "the classic relation", source, True)
            add(name + "Loc", r["n_localities"], 0, f"localities in that row ({third} third, {key})", "localities")
    for key, r in b["interaction"].items():
        values.add_interval(f"thirdDiff{ROW_TAG[key]}", r["share_diff"], r["share_diff_lo"], r["share_diff_hi"], 0,
                            "%", f"crossing speed, top third minus the other two thirds, {ROW_WORDS[key]}: "
                            "difference in share of the classic relation", source, True)
        add(f"thirdDiff{ROW_TAG[key]}Loc", r["localities"], 0,
            f"localities with both cells in that difference ({key})", "localities")
    w = res["like_with_like"]["busy"]
    for M in ("sf_v2_crossers", "sf_v2_footpath"):
        for key, r in w[M]["rows"].items():
            add(f"busy{MEASURE_TAG[M]}{ROW_TAG[key]}Beta", r["beta"], 4,
                f"busy streets, {MEASURE_WORDS[M]}, {ROW_WORDS[key]}: exponent of step frequency on population")
    c = b["crowding"]
    values.add_interval("busyCrowdSlope", c["busy_slope"], c["busy_lo"], c["busy_hi"], 2, "per min",
                        "busy-street segments: locality mean persons per minute per tenfold urban-centre population",
                        source, True)
    values.add_interval("allCrowdSlope", c["all_slope"], c["all_lo"], c["all_hi"], 2, "per min",
                        "all segments: locality mean persons per minute per tenfold urban-centre population", source,
                        True)
    add("busyCrowdMean", c["busy_mean"], 1, "busy-street segments: mean of the locality means of persons per minute",
        "per min")

    values.topic = "Exact hold-out of the lidar validation of the speed estimate"
    for key, tag in (("development", "Dev"), ("waymo_validation", "WaymoVal"), ("argoverse2", "Av"),
                     ("never_used", "Never"), ("all", "All")):
        values.add_interval(f"hold{tag}Slope", res["holdout"][key]["ols_slope"]["value"],
                            *res["holdout"][key]["ols_slope"]["ci95"], 2, "",
                            f"{key}: least-squares slope of the estimate on lidar speed", source, True)

"""Values of the sample, the populations, the robustness rows, the controls, income, field studies and the differences
between people and localities; and the tables that go with them."""
import re

import numpy as np
import pandas as pd
from scipy import stats

from utils.city_size.classic_places import classic_check
from utils.city_size.values import count as i0
from utils.city_size.values import interval as ci
from utils.city_size.values import signed as f2


def add_robustness_values(src, values, R, R2):
    add, add_ci = values.recorder("calculated in utils/city_size/robustness.py")
    ROWS = pd.read_csv(src.output / "data" / "city_size_rows.csv")
    T = {"P_speed": "Speed", "sf_v2_crossers": "SfCross", "sf_v2_footpath": "SfFoot"}
    D = {"P_speed": "crossing speed", "sf_v2_crossers": "step frequency v2, crossers",
         "sf_v2_footpath": "step frequency v2, footpaths"}
    NUM = ["One", "Two", "Three", "Four", "Five", "Six"]
    MEAS_N = {"P_speed": "crossing speed", "sf_v2_crossers": "step frequency, crossers",
              "sf_v2_footpath": "step frequency, footpaths"}

    # ------------------------------------------------------------------ data set
    values.topic = "Data and selection of footage"
    d = R2["data"]
    for k, nm, u, desc in (("localities", "dataLocalities", "localities", "localities with analysable footage"),
                           ("countries", "dataCountries", "countries", "countries of those"),
                           ("localities_indexed", "dataLocalitiesIndexed", "localities",
                            "localities indexed for the full run"), ("segments_with_detections", "dataSegments",
                                                                     "segments", "video segments with a detection "
                                                                     "file (full run)"), ("person_tracks_tracker",
                                                                                          "dataPersonTracks", "tracks",
                                                                                          "person tracks "
                                                                                          "of the tracker, "
                                                                                          "all segments"),
                           ("sf_files", "dataSfFiles", "segments", "segment files " "read by the step-frequency pass"),
                           ("sf_person_tracks", "dataSfPersonTracks", "tracks",
                            "person tracks read by the step-frequency " "pass (crossers + others >= 3 s)"),
                           ("sf_crossers", "dataSfCrossers", "tracks", "crosser tracks (step-frequency pass)"),
                           ("sf_footpath_ge3s", "dataSfFootpath", "tracks",
                            "non-crossing person tracks >= 3 s (step-frequency pass)"), ("sf_population_riders_out",
                                                                                         "dataSfPopulation", "tracks",
                                                                                         "person tracks after leaving "
                                                                                         "out riders"),
                           ("segments_with_person_tracks", "dataSegmentsPersons", "segments",
                            "segments with >= 1 such person track"), ("videos_with_person_tracks", "dataVideosPersons",
                                                                      "videos", "source videos of those segments"),
                           ("hours_with_person_tracks", "dataHoursPersons", "h",
                            "footage hours of those segments (mapping start/end)"),
                           ("segments_listed_983", "dataSegmentsListed", "segments",
                            "segments listed in the mapping for the 983 localities"), ("videos_unique_mapping",
                                                                                       "dataVideosListed", "videos",
                                                                                       "videos listed in the mapping "
                                                                                       "for the 983 localities"),
                           ("hours_listed_983", "dataHoursListed", "h", "footage hours listed in the mapping for the "
                            "983 localities"), ("P_videos_after_limit", "dataVideosSpeed", "videos",
                                                "videos with >= 1 crossing speed after the drive limit")):
        add(nm, d[k], 0, u, desc)
    # footage processed in the full run (detection files)
    for k, nm, u, nd, desc in (("processed_files", "dataProcessedFiles", "segments", 0,
                                "detection files of the full run (one per segment)"),
                               ("processed_localities", "dataProcessedLocalities", "localities", 0,
                                "localities of those files"), ("processed_videos", "dataProcessedVideos", "videos", 0,
                                                               "source videos of those files"),
                               ("processed_files_empty", "dataProcessedEmpty", "segments", 0,
                                "detection files without any detection"), ("hours_processed", "dataHoursProcessed",
                                                                           "h", 0, "footage hours processed (mapping "
                                                                           "duration of those segments)"),
                               ("hours_processed_detected_span", "dataHoursProcessedSpan", "h", 0,
                                "same, first to last detected frame"), ("hours_per_locality_median",
                                                                        "dataHoursLocMedian", "h", 1,
                                                                        "processed hours per locality, median"),
                               ("hours_per_locality_mean", "dataHoursLocMean", "h", 1,
                                "processed hours per locality, mean"), ("hours_per_locality_min", "dataHoursLocMin",
                                                                        "h", 2,
                                                                        "processed hours per locality, minimum"),
                               ("hours_per_locality_max", "dataHoursLocMax", "h", 0,
                                "processed hours per locality, maximum")):
        add(nm, d[k], nd, u, desc)
    # hours against the cap (reproduced footage draw, tools/full_run/crossings/selection_draw.py)
    SDJ = "results/full_run/footage/selection_draw.csv.gz"
    for k, nm, u, nd, desc in (("cap_hours", "dataCapHours", "h", 0, "cap of footage per locality in the final "
                                "pass's config"), ("hours_analysed", "dataHoursAnalysed", "h", 0,
                                                   "footage hours analysed (drawn segments, last one cut to the cap)"),
                               ("hours_per_locality_max_analysed", "dataHoursLocMaxAnalysed", "h", 0,
                                "analysed hours per locality, maximum"), ("hours_per_locality_median_analysed",
                                                                          "dataHoursLocMedianAnalysed", "h", 1,
                                                                          "analysed hours per locality, median"),
                               ("hours_per_locality_mean_analysed", "dataHoursLocMeanAnalysed", "h", 1,
                                "analysed hours per locality, mean"), ("localities_drawn", "dataLocDrawn",
                                                                       "localities", 0,
                                                                       "localities with at least one drawn segment"),
                               ("localities_at_cap", "dataLocAtCap", "localities", 0,
                                "localities whose draw reached the cap"), ("localities_file_hours_over_cap",
                                                                           "dataLocFilesOverCap", "localities", 0,
                                                                           "localities whose detection files "
                                                                           "sum to more than the cap"),
                               ("file_hours_over_cap_max_excess", "dataFilesOverCapMaxH", "h", 0,
                                "largest excess of file hours over the cap"), ("file_hours_over_cap_median_excess",
                                                                               "dataFilesOverCapMedH", "h", 1,
                                                                               "median excess of file hours "
                                                                               "over the cap " "(those localities)"),
                               ("segments_drawn", "dataSegmentsDrawn", "segments", 0, "segments drawn (analysed)"),
                               ("files_undrawn", "dataFilesUndrawn", "files", 0,
                                "detection files on the volume that the draw did not reach"),
                               ("files_undrawn_localities", "dataFilesUndrawnLoc", "localities", 0,
                                "localities of those files"), ("hours_undrawn", "dataHoursUndrawn", "h", 0,
                                                               "hours of those files"),
                               ("segments_cut", "dataSegmentsCut", "segments", 0, "last drawn segments "
                                "cut to the remaining budget"), ("hours_cut", "dataHoursCut", "h", 0,
                                                                 "hours cut from those segments")):
        add(nm, d[k], nd, u, desc, source=SDJ)

    # ------------------------------------------------------------------ funnel
    values.topic = "Selection of tracks"
    STEPN = {"P_speed": ["Picks", "Analysed", "Reliable", "Drive", "Fifty"],
             "sf_v2_crossers": ["Tracked", "NoRiders", "Valid", "Located", "Drive", "Fifty"],
             "sf_v2_footpath": ["Tracked", "NoRiders", "Valid", "Located", "Drive", "Fifty"]}
    for M, f in R2["funnel"].items():
        for s, nm in zip(f, STEPN[M]):
            add(f"fun{T[M]}{nm}", s["n"], 0, "tracks", f"{D[M]}: {s['step']}")
            if s["share_out"] is not None:
                add(f"fun{T[M]}{nm}Out", 100 * s["share_out"], 1, "%",
                    f"{D[M]}: share left out at the step '{s['step']}'")
        add(f"fun{T[M]}KeptPct", 100 * f[-1]["n"] / f[0]["n"], 1, "%", f"{D[M]}: share of the first step kept in "
            f"the >= 50 analysis")

    # ------------------------------------------------------------------ populations and match
    values.topic = "Population of the localities"
    for M, p in R2["populations"].items():
        t = T.get(M, "All")
        for dfn, dn in (("ghsl", "Ghsl"), ("mapping", "Map")):
            q = p[dfn]
            add(f"pop{t}{dn}N", q["n"], 0, "localities", f"{M}: localities with a {dfn} population")
            for k, kn in (("min", "Min"), ("median", "Median"), ("max", "Max")):
                add(f"pop{t}{dn}{kn}", q[k], 0, "persons", f"{M}: {k} {dfn} population")
                add(f"pop{t}{dn}{kn}M", q[k] / 1e6, 2 if q[k] < 1e7 else 1, "million",
                    f"{M}: {k} {dfn} population, millions")
    for M, m in R2["ghsl_match"].items():
        t = T.get(M, "All")
        for k, kn in (("contains", "Contains"), ("nearest_within_10km", "Nearest"), ("unmatched", "Unmatched")):
            add(f"match{t}{kn}", m[k], 0, "localities", f"{M}: GHSL match rule result '{k}'")
        add(f"match{t}NearestKm", m["median_distance_nearest_km"], 1, "km",
            f"{M}: median distance of the nearest-centre matches")
        if "suburbs" in m:
            add(f"match{t}Suburbs", m["suburbs"], 0, "localities", f"{M}: localities sharing a GHSL centre with a "
                f"larger one (left out by the suburb row)")
            add(f"match{t}Shared", m["shared_centres"], 0, "localities",
                f"{M}: localities whose GHSL centre holds another " f"analysed locality")
            add(f"match{t}Centres", m["centres"], 0, "urban centres", f"{M}: urban centres of the matched localities")
            add(f"match{t}CentresMultiCountry", m["centres_multi_country"], 0, "urban centres",
                f"{M}: urban centres whose matched localities lie in more than one country")

    # ------------------------------------------------------------------ classes
    values.topic = "Classes of city size"
    for M, cl in R2["classes"].items():
        for i, c in enumerate(cl):
            p = f"cls{T[M]}{NUM[i]}"
            add(f"{p}N", c["n"], 0, "localities", f"{D[M]}: GHSL class {c['class']}, localities")
            add(f"{p}Cty", c["countries"], 0, "countries", f"{D[M]}: GHSL class {c['class']}, countries")
            nd = 3
            add_ci(f"{p}Mean", c["mean"], c["lo"], c["hi"], nd, "m/s (as estimated)" if M == "P_speed" else "Hz",
                   f"{D[M]}: class {c['class']} mean of locality means, CI clustered by country", sign=False)
            add_ci(f"{p}Pct", c["pct"], c["pct_lo"], c["pct_hi"], 1, "% of mean" + (" (real)" if M == "P_speed"
                                                                                    else ""),
                   f"{D[M]}: class {c['class']}, difference from the GHSL-sample mean")
            add(f"{p}MedianPopM", c["median_pop"] / 1e6, 2, "million",
                f"{D[M]}: class {c['class']} median GHSL population")

    # ------------------------------------------------------------------ robustness rows
    values.topic = "Robustness of the relation with city size"
    RN = {"thr30": "ThrThirty", "thr50": "ThrFifty", "thr100": "ThrHundred", "mixed": "Mixed", "density": "Density",
          "no_suburbs": "NoSuburbs", "composition": "Composition", "below_classic_pooled": "BelowClassicPool",
          "below_classic_within": "BelowClassicWithin", "below1m_pooled": "BelowOneMPool",
          "below1m_within": "BelowOneMWithin", "quadratic": "Quadratic", "between_ghsl": "BetweenGhsl",
          "between_map": "BetweenMap", "log_difference": "LogDiff", "iv_ghsl_by_map": "IvGhsl",
          "iv_map_by_ghsl": "IvMap", "day_alone_pooled": "DayAlonePool", "day_alone_within": "DayAloneWithin",
          "channel_pooled": "ChannelPool", "channel_within": "ChannelWithin", "channel_crossings": "ChannelCrossings",
          "stature_without": "StatureWithout", "stature_with": "StatureWith", "temp_adj_pooled": "TempAdjPool",
          "temp_adj_within": "TempAdjWithin"}
    # counts of the rows added after the main results (exploratory)
    RNEW = {"n_tracks": ("Tracks", "tracks"), "n_countries": ("Countries", "countries"),
            "n_channels": ("Channels", "channels"), "n_cells": ("Cells", "locality-by-channel cells"),
            "channels_in_two_plus_countries": ("ChannelsMultiCountry", "channels filming in two or more countries")}
    for M, rb in R2["robustness"].items():
        for k, r in rb["rows"].items():
            p = f"rob{T[M]}{RN[k]}"
            add_ci(f"{p}Pct", r["pct"], r["pct_lo"], r["pct_hi"], 2, "% per tenfold" + (" (real)" if M == "P_speed"
                                                                                        else ""),
                   f"{D[M]}: robustness row {k}")
            add_ci(f"{p}Est", r["slope"], r.get("lo", r["slope"] - 1.96 * r.get("se", 0)),
                   r.get("hi", r["slope"] + 1.96 * r.get("se", 0)), 4, "per unit x (as estimated)",
                   f"{D[M]}: robustness row {k}, slope as estimated")
            if "n_localities" in r:
                add(f"{p}N", r["n_localities"], 0, "localities", f"{D[M]}: robustness row {k}, localities "
                    f"(countries for " f"between rows)")
            if r.get("exploratory") and k != "composition":
                for c_, (nm, u) in RNEW.items():
                    if c_ in r:
                        add(f"{p}{nm}", r[c_], 0, u, f"{D[M]}: robustness row {k} (exploratory, added later), "
                            f"{u}")
            if "first_stage_F_iid" in r:
                add(f"{p}F", r["first_stage_F_iid"], 0, "", f"{D[M]}: first-stage F (iid), {k}")
            # share of the classic relation (%): speed with the common-shift constant; step frequency with the
            # literature and the lidar elasticity
            for tag, nm in (("speed", "Share"), ("lit", "ShareLit"), ("lidar", "ShareLidar")):
                if f"share_{tag}" in r:
                    add_ci(f"{p}{nm}", r[f"share_{tag}"], r[f"share_{tag}_lo"], r[f"share_{tag}_hi"], 1,
                           "% of classic", f"{D[M]}: robustness row {k}, share of the classic relation" +
                           ("" if tag == "speed" else f" (elasticity {tag})"))
    # range of the point shares of the rows with the annual mean temperature as a covariate (both conversions of
    # step frequency)
    tsh = {f"{M}, {k}, {tag}": r[f"share_{tag}"] for M, rb in R2["robustness"].items()
           for k, r in rb["rows"].items() if k.startswith("temp_adj")
           for tag in ("speed", "lit", "lidar") if f"share_{tag}" in r}
    for nm, f_ in (("Min", min), ("Max", max)):
        key = f_(tsh, key=tsh.get)
        add(f"robTempAdjShare{nm}", tsh[key], 1, "% of classic", f"rows with the annual mean temperature: "
            f"{nm.lower()} point share of the classic relation over measures, models and conversions ({key})")

    # specification curve (every slope on population already computed, as a share of the classic relation)
    SCv = R2["specification_curve"]
    SCD = "calculated in utils/city_size/robustness.py (specification curve)"
    add("specN", SCv["n"], 0, "specifications", "specification curve: estimates (main and robustness rows, three "
        "measures)", SCD)
    add("specExclZeroN", SCv["n_excluding_zero"], 0, "specifications", "specification curve: 95 % CI excludes zero",
        SCD)
    add("specExclZeroPct", 100 * SCv["n_excluding_zero"] / SCv["n"], 0, "%", "specification curve: share of "
        "estimates whose 95 % CI excludes zero", SCD)
    add("specAboveZeroN", SCv["n_above_zero"], 0, "specifications", "specification curve: 95 % CI above zero", SCD)
    add("specBelowZeroN", SCv["n_below_zero"], 0, "specifications", "specification curve: 95 % CI below zero", SCD)
    add("specMaxUp", SCv["max_upper"], 1, "% of classic", "specification curve: largest upper 95 % limit (step "
        "frequency with the literature elasticity)", SCD)
    add("specMaxUpRow", 0, text=SCv["max_upper_row"], desc="row of specMaxUp", source=SCD)
    add("specMaxUpLidar", SCv["max_upper_lidar"], 1, "% of classic", "specification curve: largest upper 95 % limit, "
        "lidar elasticity for step frequency", SCD)
    add("specMaxPoint", SCv["max_point"], 1, "% of classic", "specification curve: largest point estimate", SCD,
        sign=True)
    add("specMedian", SCv["median_point"], 1, "% of classic", "specification curve: median point estimate", SCD,
        sign=True)

    values.topic = "Classic relation between city size and pace"
    add("classicMaxPopM", R2["classic_max_pop"] / 1e6, 0, "million",
        "population cut-off of the restricted rows, above the classic study's largest place (Brooklyn, 2,602,000)")
    # The classic study's 15 places as the original gives them (population, number timed, mean time over 50 ft).
    BCSV = src.label("field/bornstein_1976.csv")
    BP = src.csv("field/bornstein_1976.csv")
    FT_ = 0.3048
    BP["v_ms"] = BP.speed_m_per_min / 60.0
    BP["v_fts"] = BP.v_ms / FT_
    BP["lp"] = np.log10(BP.population)
    CUTS = {"All": 0, "FiftyK": 50_000, "HundredK": 100_000}     # definitions of the subsets (places of at least ...)
    for nm, cut in CUTS.items():
        sub = BP[BP.population >= cut]
        lr = stats.linregress(sub.lp, sub.v_fts)
        t_ = stats.t.ppf(0.975, len(sub) - 2)
        lo, hi = lr.slope - t_ * lr.stderr, lr.slope + t_ * lr.stderr
        desc = (f"classic places refit (values given in the original), "
                f"{'all' if not cut else f'population >= {cut:,}'}")
        add_ci(f"classicRefit{nm}Fts", lr.slope, lo, hi, 2, "ft/s per tenfold", desc + ": slope, OLS, t interval",
               BCSV, sign=False)
        add_ci(f"classicRefit{nm}Ms", lr.slope * FT_, lo * FT_, hi * FT_, 3, "m/s per tenfold",
               desc + ": slope in m/s", BCSV, sign=False)
        add(f"classicRefit{nm}Intercept", lr.intercept, 2, "ft/s", desc + ": intercept", BCSV, sign=True)
        add(f"classicRefit{nm}R", lr.rvalue, 2, "", desc + ": r", BCSV)
        add(f"classicRefit{nm}N", len(sub), 0, "places", desc + ": places", BCSV)
    _lrA = stats.linregress(BP.lp, BP.v_fts)
    add("classicRefitAllRsq", _lrA.rvalue ** 2, 2, "", "classic places refit, all places: r squared (the "
        "original gives 0.82)", BCSV)
    # How much the classic slope rests on single places (utils/city_size/classic_places.py), on the scale of the
    # classic slope in % of our mean crossing speed per tenfold
    CC = classic_check(BP.place, BP.population, BP.v_fts,
                       R["classic_pct_per_tenfold_at_mean"] / R["literature"]["classic_fts_per_tenfold"])
    CCS = "calculated in utils/city_size/classic_places.py"
    CCU = "% of mean speed per tenfold"
    add_ci("classicByPlacePct", CC["slope"], CC["lo"], CC["hi"], 1, CCU, "classic slope fitted again from the 15 "
           "places, % of our mean crossing speed per tenfold: OLS, t interval", CCS, sign=False)
    add_ci("classicByPlaceBoot", CC["slope"], CC["boot_lo"], CC["boot_hi"], 1, CCU, "classic slope fitted again from "
           f"the 15 places, percentile interval of a bootstrap over places ({CC['boot_draws']:,} draws, seed "
           f"{CC['boot_seed']})", CCS, sign=False)
    for p_, b_ in CC["leave_one_out"].items():
        add("classicByPlaceWithout" + re.sub("[^A-Za-z]", "", p_), b_, 1, CCU,
            f"classic slope with {p_} left out", CCS)
    for nm, key in (("Min", "loo_min_place"), ("Max", "loo_max_place")):
        add(f"classicByPlaceLeaveOneOut{nm}", CC["leave_one_out"][CC[key]], 1, CCU,
            f"classic slope, one place left out: {'smallest' if nm == 'Min' else 'largest'} of the 15", CCS)
        add(f"classicByPlaceLeaveOneOut{nm}Place", 0, text=CC[key], desc=f"place left out for "
            f"classicByPlaceLeaveOneOut{nm}", source=CCS)
    for nm, key, side in (("Large", "large", f">= {CC['cut']:,}"), ("Small", "small", f"< {CC['cut']:,}")):
        add(f"classicByPlace{nm}N", CC[f"{key}_n"], 0, "places", f"classic places with population {side}", CCS)
        if CC[key] is not None:
            add_ci(f"classicByPlace{nm}Pct", *CC[key], 1, CCU, f"classic slope from the places with population {side} "
                   "only: OLS, t interval", CCS, sign=False)
    for nm, bound in (("Ten", "10"), ("Zero", "0")):
        k_, names_ = CC[f"drops_{bound}"]
        desc_ = (f"classic places to drop, at each step the one whose removal lowers the slope most, before the 95 % "
                 f"interval of the slope includes {bound} % per tenfold")
        if k_ is None:
            add(f"classicByPlaceDropsTo{nm}", 0, text="not reached", desc=desc_ + " (not reached with 3 places left)",
                source=CCS)
        else:
            add(f"classicByPlaceDropsTo{nm}", k_, 0, "places", desc_, CCS)
            add(f"classicByPlaceDropsTo{nm}Order", 0, text=", ".join(names_), desc="places dropped, in order, for "
                f"classicByPlaceDropsTo{nm}", source=CCS)
    add("classicWalkers", int(BP.n.sum()), 0, "pedestrians", "pedestrians timed in the classic study, sum over "
        "the 15 places (the original gives 309)", BCSV)
    add("classicMinN", int(BP.n.min()), 0, "pedestrians", "smallest number of pedestrians timed in a classic place",
        BCSV)
    add("classicMaxN", int(BP.n.max()), 0, "pedestrians", "largest number of pedestrians timed in a classic place",
        BCSV)
    add("classicCityMeanTime", float(BP.time_s[BP.population > 200_000].mean()), 1, "s",
        "mean time over 50 ft of the classic places above 200,000 inhabitants (the original gives 9.8 s)", BCSV)
    for nm, cut in (("FiftyK", 50_000), ("HundredK", 100_000)):
        add(f"classicPlacesBelow{nm}", int((BP.population < cut).sum()), 0, "places",
            f"classic places below {cut:,} inhabitants", BCSV)
    for nm, i in (("Largest", BP.population.idxmax()), ("Smallest", BP.population.idxmin())):
        add(f"classic{nm}Place", 0, text=BP.place[i], desc=f"{nm.lower()} classic place", source=BCSV)
        add(f"classic{nm}Pop", BP.population[i], 0, "inhabitants", f"population of the {nm.lower()} classic place",
            BCSV)
    add("classicLargestPopM", BP.population.max() / 1e6, 1, "million",
        "population of the largest classic place, million", BCSV)
    # like-for-like: our slopes in real m/s per tenfold = share of the classic relation x classic slope (m/s), the same
    # draws as the % values (share = speed-term % / classic %, so m/s = share x 0.262 exactly)
    values.topic = "City size and pace in metres per second"
    CMS = R["literature"]["classic_fts_per_tenfold"] * FT_
    for M in T:
        r0 = ROWS[(ROWS.measure == M) & (ROWS.spec == "pooled_ghsl")].iloc[0]
        rb = R2["robustness"][M]["rows"]["below_classic_pooled"]
        tags = (("", "share", "speed"),) if M == "P_speed" else (("Lit", "share_lit", "lit"),
                                                                 ("Lidar", "share_lidar", "lidar"))
        for tg, col, rtag in tags:
            add_ci(f"msPerTenfold{T[M]}{tg}Primary", r0[col] * CMS, r0[col + "_lo"] * CMS, r0[col + "_hi"] * CMS, 3,
                   "m/s per tenfold (real)", f"{D[M]}, primary row (GHSL, pooled): slope in speed "
                   f"terms, m/s per tenfold" + ("" if M == "P_speed" else f", elasticity {rtag}"),
                   "calculated in utils/city_size/main_results.py")
            add_ci(f"msPerTenfold{T[M]}{tg}BelowClassic", rb[f"share_{rtag}"] / 100 * CMS, rb[f"share_{rtag}_lo"] /
                   100 * CMS, rb[f"share_{rtag}_hi"] / 100 * CMS, 3, "m/s per tenfold (real)",
                   f"{D[M]}, row below the classic cut-off, pooled: slope in speed terms, m/s per tenfold" +
                   ("" if M == "P_speed" else f", elasticity {rtag}"))
    # table of the 15 places
    _L = [r"\begin{tabular}{llrrrr}", r"\toprule",
          r"Place & Country & Population & Pedestrians & Time over 50 ft (s) & Speed (m\,s$^{-1}$) \\",
          r"\midrule"]
    for r_ in BP.sort_values("population").itertuples():
        _L.append(f"{r_.place} & {r_.country} & {r_.population:,} & {r_.n} & {r_.time_s:.1f} $\\pm$ {r_.sd_s:.1f} "
                  f"& {r_.v_ms:.2f} \\\\")
    _L += [r"\bottomrule", r"\end{tabular}"]
    values.table("classic_places", _L)
    values.topic = "Robustness of the relation with city size"
    for M, rb in R2["robustness"].items():
        q = rb["rows"]["quadratic"]
        add_ci(f"rob{T[M]}QuadLinearEst", q["linear"], q["linear"] - 1.96 * q["linear_se"], q["linear"] + 1.96 *
               q["linear_se"], 4, "per tenfold (as estimated)", f"{D[M]}: linear term at the mean, quadratic model")

    # ------------------------------------------------------------------ controls
    values.topic = "Companions and crowding"
    CN = {"companion_primary": "CompPrimary", "companion_strict": "CompStrict", "companion_loose": "CompLoose",
          "companion_vs_alone": "CompAlone", "companion_held": "CompHeld", "crowding_video": "CrowdVideo",
          "crowding_locality": "CrowdLocality"}
    for M, c in R2["controls"].items():
        for k, r in c["rows"].items():
            if k == "crowding_quintiles":
                for i, v in enumerate(r["pct"]):
                    add(f"ctlEd{T[M]}Quint{NUM[i]}", v, 2, "% of mean" + (" (real)" if M == "P_speed" else ""),
                        f"{D[M]}: crowding quintile {i + 1} within locality, demeaned value", sign=True)
                continue
            p = f"ctlEd{T[M]}{CN[k]}"
            add_ci(f"{p}Pct", r["pct"], r["pct_lo"], r["pct_hi"], 1, "% of mean" + (" (real)" if M == "P_speed"
                                                                                    else ""), f"{D[M]}: control {k}")
            add(f"{p}N", r["n"], 0, "tracks", f"{D[M]}: control {k}, tracks contributing")
            add(f"{p}Videos", r["videos"], 0, "videos", f"{D[M]}: control {k}, videos contributing")
            add(f"{p}P", r["p_one_sided"], 4, "", f"{D[M]}: control {k}, one-sided p",
                text=("<0.0001" if r["p_one_sided"] < 1e-4 else f"{r['p_one_sided']:.4f}"))
    for M, s in R2.get("companion_share", {}).items():
        for k, v in s.items():
            add(f"compShareEd{T[M]}{k.capitalize()}", 100 * v, 1, "%", f"{D[M]}: share with a companion, {k} rule")
    wc = R2["waymo_companion"]
    for k, nm in (("primary", "Primary"), ("loose", "Loose")):
        w = wc[k]
        add_ci(f"waymoComp{nm}Diff", w["diff"], *w["ci95"], 3, "m/s",
               f"Waymo: model error accompanied - alone, {k} rule", "results/full_run/lidar/waymo_companion.json")
        add(f"waymoComp{nm}N", w["accompanied"], 0, "tracks", f"Waymo: accompanied tracks, {k} rule",
            "results/full_run/lidar/waymo_companion.json")
    w = wc["primary"]
    add("waymoCompRefAcc", w["ref_speed_accompanied"], 2, "m/s", "Waymo: lidar speed, accompanied (primary)",
        "results/full_run/lidar/waymo_companion.json")
    add("waymoCompRefAlone", w["ref_speed_alone"], 2, "m/s", "Waymo: lidar speed, alone (primary)",
        "results/full_run/lidar/waymo_companion.json")
    add("waymoCompStrictN", wc["strict"]["accompanied"], 0, "tracks", "Waymo: accompanied tracks, strict rule",
        "results/full_run/lidar/waymo_companion.json")

    # ------------------------------------------------------------------ income and field studies
    values.topic = "Income and pace"
    WN = {"alone": "Alone", "stature": "Stature", "valid_share": "ValidShare", "crowding": "Crowding",
          "latitude": "Latitude", "all": "All"}
    for M, w in R2["income_rows"].items():
        for k, nm in WN.items():
            r = w[k]
            if M == "P_speed":     # real units (common-shift constant); as estimated under ...PctEst
                add_ci(f"wealthEd{T[M]}{nm}Pct", r["real_pct"], r["real_pct_lo"], r["real_pct_hi"], 1,
                       "% per tenfold GDP per head (real)", f"{D[M]}: wealth row {k}, real units (/common-shift "
                       f"constant, draws)", src.label("wealth/wealth_rows.csv"))
                add_ci(f"wealthEd{T[M]}{nm}PctEst", r["pct"], r["pct_lo"], r["pct_hi"], 1,
                       "% per tenfold GDP per head (as estimated)", f"{D[M]}: wealth row {k}, as estimated",
                       src.label("wealth/wealth_rows.csv"))
            else:
                add_ci(f"wealthEd{T[M]}{nm}Pct", r["pct"], r["pct_lo"], r["pct_hi"], 1, "% per tenfold GDP per head",
                       f"{D[M]}: wealth row {k}", src.label("wealth/wealth_rows.csv"))
            add(f"wealthEd{T[M]}{nm}N", r["n"], 0, "localities", f"{D[M]}: wealth row {k}, localities",
                src.label("wealth/wealth_rows.csv"))
        add(f"wealthEd{T[M]}RhoCountry", w["spearman_country"], 2, "",
            f"{D[M]}: Spearman of country means with log GDP per head", src.label("wealth/wealth_rows.csv"))
        add(f"wealthEd{T[M]}RhoCountryN", w["n_countries_spearman"], 0, "countries",
            f"{D[M]}: countries in that Spearman", src.label("wealth/wealth_rows.csv"))
    values.topic = "Comparison with field studies"
    for M in T:
        f = R2["field"][M]
        add_ci(f"field{T[M]}Rho", f["rho"], *f["ci95"], 2, "", f"{D[M]}: Spearman with Wiseman 2006 city walking "
               f"times (faster = positive)", f["source"])
        add(f"field{T[M]}N", f["n"], 0, "cities", f"{D[M]}: cities matched to Wiseman 2006", f["source"])
        add(f"field{T[M]}P", f["p_one_sided_positive"], 2, "", f"{D[M]}: one-sided p (positive), Wiseman 2006",
            f["source"])
    add("fieldWisemanN", R2["field"]["n_wiseman"], 0, "cities", "cities in Wiseman 2006",
        R2["field"]["P_speed"]["source"])
    # Levine and Norenzayan 1999 and the pooled test (new names only)
    for M in T:
        for k, nm, lab in (("levine", "Lev", "Levine 1999 country walking speeds"),
                           ("pooled", "Pool", "Wiseman 2006 + Levine 1999 pooled, ranks within study")):
            f = R2["field"][M][k]
            add_ci(f"field{nm}{T[M]}Rho", f["rho"], *f["ci95"], 2, "",
                   f"{D[M]}: Spearman with {lab} (faster = positive), " f"bootstrap CI", f["source"])
            add(f"field{nm}{T[M]}N", f["n"], 0, "places", f"{D[M]}: places matched, {lab}", f["source"])
            add(f"field{nm}{T[M]}P", f["p_one_sided_positive"], 2, "",
                f"{D[M]}: one-sided permutation p (positive), {lab}", f["source"])
            add(f"field{nm}{T[M]}NCity", f["matched_by"].get("locality", 0), 0, "places",
                f"{D[M]}: matched by named city, {lab}", f["source"])
            add(f"field{nm}{T[M]}NCountry", f["matched_by"].get("country", 0), 0, "places",
                f"{D[M]}: matched by country mean, {lab}", f["source"])
    LI = R2["field"]["levine_internal"]
    add("fieldLevineN", R2["field"]["n_levine"], 0, "countries", "countries in Levine and Norenzayan 1999",
        LI["source"])
    add("fieldLevSpeedMean", LI["levine_field_speed_mean_sd"][0], 2, "m/s", "Levine 1999: mean walking speed over the "
        "31 countries", LI["source"])
    add("fieldLevSpeedSD", LI["levine_field_speed_mean_sd"][1], 2, "m/s", "Levine 1999: SD of walking speed over the "
        "31 countries", LI["source"])
    add("fieldLevGdpYear", LI["levine_gdp_year_used"], 0, "", "Levine 1999: year of GDP per head (mean measurement "
        "year 1993.5, rounded)", LI["source"], text=str(LI["levine_gdp_year_used"]))
    for k, nm, lab in (("levine_field_vs_log10_population_mapping", "Pop",
                        "log10 population of the named city (mapping)"), ("levine_field_vs_log10_population_ghsl",
                                                                          "PopGhsl",
                                                                          "log10 population of the named "
                                                                          "city (GHSL urban centre)"),
                       ("levine_field_vs_log10_gdp_ppp", "Gdp", "log10 GDP per " "head PPP in the GDP year"),
                       ("levine_field_vs_log10_gdp_ppp_mean_1992_1995", "GdpMean",
                        "mean log10 GDP per head PPP 1992-1995")):
        f = LI[k]
        add_ci(f"fieldLev{nm}Rho", f["rho"], *f["ci95"], 2, "",
               f"Levine 1999 walking speed: Spearman with {lab}, bootstrap CI", LI["source"])
        add(f"fieldLev{nm}N", f["n"], 0, "countries", f"Levine 1999: countries in the Spearman with {lab}",
            LI["source"])
        add(f"fieldLev{nm}P", f["p_one_sided_positive"], 3, "",
            f"Levine 1999: one-sided permutation p (positive), {lab}", LI["source"])
    values.topic = "Income groups"
    add("incomeUnclassifiedN", len(R2["income_unclassified_countries"]), 0, "countries",
        "countries without a World Bank income group (FY2025)")
    for g in R2["sample_by_region"]["income"]:                       # official classification
        nm = {"Low": "Low", "Lower-middle": "LowerMiddle", "Upper-middle": "UpperMiddle", "High": "High",
              "Not classified": "Unclassified"}[g["group"]]
        add(f"income{nm}Loc", g["localities"], 0, "localities",
            f"localities in World Bank income group {g['group']} (FY2025)")
        add(f"income{nm}Cty", g["countries"], 0, "countries",
            f"countries in World Bank income group {g['group']} (FY2025)")
        add(f"income{nm}LocSpeed", g["loc50_P_speed"], 0, "localities",
            f"localities with >= 50 crossing speeds, income " f"group {g['group']}")
    add("incomeStandinDiffLoc", R2["income_vs_standin"]["localities_differing"], 0, "localities",
        "localities whose official income group differs from the earlier GDP-based stand-in")
    add("incomeStandinDiffCty", R2["income_vs_standin"]["countries_differing"], 0, "countries", "countries of those")

    # ------------------------------------------------------------------ numbers shown in the figures
    values.topic = "Numbers shown in the figures"
    pn = R2["panel_n"]
    add("nFigSampleASpeed", pn["fig_sample_a_speed"], 0, "localities", "sample map: localities of the main speed "
        "analysis (>= 50)")
    add("nFigSampleASfOnly", pn["fig_sample_a_sf_only"], 0, "localities",
        "sample map: localities only in a step-frequency analysis")
    add("nFigSampleAOther", pn["fig_sample_a_other"], 0, "localities", "sample map: other localities of the data set "
        "(< 50 in every measure)")
    for M in T:
        add(f"nFigSampleB{T[M]}", pn[f"fig_sample_b_{M}"], 0, "localities",
            f"population of the sample: {D[M]}, localities (>= 50)")
        add(f"nFigSampleB{T[M]}Ghsl", pn[f"fig_sample_b_{M}_ghsl"], 0, "localities",
            "population of the sample: of those with a GHSL population")
        add(f"nFigSampleC{T[M]}", pn[f"fig_sample_c_{M}"], 0, "localities",
            f"tracks per locality: {D[M]}, localities with >= 1 track")
        add(f"nFigCitySize{T[M]}", R[M]["localities_ghsl"], 0, "localities",
            f"city-size figure: {D[M]}, GHSL localities (>= 50)", "calculated in utils/city_size/main_results.py")
        add(f"nFigVariation{T[M]}", R[M]["localities_50"], 0, "localities",
            f"variation figure, spread: {D[M]}, localities (>= 50)", "calculated in utils/city_size/main_results.py")
        add(f"nFigVariationB{T[M]}Tracks", pn["fig_sample_mixed_tracks"][M], 0, "tracks",
            f"variation figure, shares of variance: {D[M]}, tracks in the mixed model",
            "calculated in utils/city_size/main_results.py")
        add(f"nFigVariationC{T[M]}Split", R[M]["reliability"]["localities_split"], 0, "localities",
            f"variation figure, reliability: {D[M]}, localities in the split-half",
            "calculated in utils/city_size/main_results.py")
    add("nFigValidationA", R["pooled_model"]["n"], 0, "tracks",
        "validation figure, speed: lidar tracks (Waymo + Argoverse 2)",
        "calculated in utils/city_size/main_results.py")
    add("nFigValidationB", R["lidar_elasticity"]["n"], 0, "tracks",
        "validation figure, step frequency: v2-valid lidar tracks", "calculated in utils/city_size/main_results.py")
    add("nFigValidationCCross", R["agreement"]["crossers"]["n"], 0, "localities",
        "validation figure, agreement: localities, crossers", "calculated in utils/city_size/main_results.py")
    add("nFigValidationCFoot", R["agreement"]["footpath"]["n"], 0, "localities",
        "validation figure, agreement: localities, footpaths", "calculated in utils/city_size/main_results.py")
    add("nFigCalibrationWaymo", R["calibration"]["n_tracks_waymo"], 0, "tracks", "calibration figure: Waymo tracks",
        "calculated in utils/lidar/conversion.py")
    add("nFigCalibrationAvTwo", R["calibration"]["n_tracks_av2"], 0, "tracks",
        "calibration figure: Argoverse 2 tracks", "calculated in utils/lidar/conversion.py")

    # ------------------------------------------------------------------ largest and smallest shares
    values.topic = "Largest and smallest shares of the classic relation"
    SPN = {"pooled_ghsl": "GHSL, pooled", "pooled_map": "mapping, pooled", "within_ghsl": "GHSL, within country",
           "within_map": "mapping, within country", "gdp_ghsl": "GHSL, with GDP per head",
           "gdp_map": "mapping, with GDP per head"}
    MN = {"P_speed": "crossing speed", "sf_v2_crossers": "step frequency of crossers",
          "sf_v2_footpath": "step frequency on footpaths"}
    sh = []
    for r in ROWS.itertuples():
        if r.spec not in SPN:
            continue
        sp = r.measure == "P_speed"
        lab = f"{MN[r.measure]}, {SPN[r.spec]}"
        sh.append({"lab": lab, "v": 100 * (r.share if sp else r.share_lit),
                   "v_lidar": 100 * (r.share if sp else r.share_lidar),
                   "hi": 100 * (r.share_hi if sp else r.share_lit_hi),
                   "up": 100 * (r.share_up95 if sp else r.share_lit_up95), "hi_lidar": 100 *
                   (r.share_hi if sp else r.share_lidar_hi), "up_lidar": 100 *
                   (r.share_up95 if sp else r.share_lidar_up95)})
    sh = pd.DataFrame(sh)
    assert len(sh) == 18
    add("mainRowsN", len(sh), 0, "rows", "rows of the city-size table (3 measures x 6 specifications)",
        "calculated in utils/city_size/main_results.py")
    for col, nm, desc in (("v", "Min", "smallest point share of the classic relation"),
                          ("v", "Max", "largest point share of the classic relation")):
        i = sh[col].idxmin() if nm == "Min" else sh[col].idxmax()
        add(f"mainShare{nm}", sh.v[i], 1, "% of classic", f"city-size table, literature elasticity for "
            f"step frequency: {desc}", "calculated in utils/city_size/main_results.py", sign=True)
        add(f"mainShare{nm}Row", 0, text=sh.lab[i], desc=f"row of mainShare{nm}",
            source="calculated in utils/city_size/main_results.py")
    for col, nm, desc in (("v_lidar", "Lidar", "largest point share of the classic relation, lidar elasticity for "
                                               "step frequency"),
                          ("hi", "CiUpper", "largest upper limit of the two-sided 95 % CI"),
                          ("up", "Up", "largest one-sided 95 % upper limit"), ("hi_lidar", "CiUpperLidar",
                                                                               "largest upper limit of the "
                                                                               "two-sided 95 "
                                                                               "% CI, lidar elasticity "
                                                                               "for step frequency"),
                          ("up_lidar", "UpLidar", "largest one-sided 95 % upper limit, lidar elasticity "
                           "for step frequency")):
        i = sh[col].idxmax()
        add(f"mainShareMax{nm}", sh[col][i], 1, "% of classic",
            f"city-size table: {desc} (share of the classic relation)",
            "calculated in utils/city_size/main_results.py")
        add(f"mainShareMax{nm}Row", 0, text=sh.lab[i], desc=f"row of mainShareMax{nm}",
            source="calculated in utils/city_size/main_results.py")
    # individual against locality variation (lidar tracks of the calibration; real units)
    values.topic = "Differences between people and between localities"
    IV = R2["individual_vs_locality"]
    for k, nm, nd, u, desc in (("sd_pooled", "lidarSdPooled", 2, "m/s", "lidar walking speed, SD between pedestrians, "
                                "pooled (calibration tracks)"), ("sd_within", "lidarSdWithin", 2, "m/s",
                                                                 "lidar walking speed, SD between pedestrians within "
                                                                 "recording/log"), ("err_share_r2", "lidarErrShare", 2,
                                                                                    "",
                                                                                    "share of the variance of single "
                                                                                    "estimates not explained by "
                                                                                    "lidar speed (1 - r^2)"),
                               ("err_share_ad", "lidarErrShareAd", 2, "",
                                "variance of (estimate - AD x lidar) / variance of the estimate"),
                               ("var_ratio_pooled_true", "varRatioIndLoc", 0, "",
                                "variance ratio: lidar SD between pedestrians (pooled)^2 / SD of locality "
                                "means net of " "noise (real)^2"), ("var_ratio_within_true", "varRatioIndLocWithin", 0,
                                                                    "",
                                                                    "variance ratio: lidar SD within recording^2 / "
                                                                    "SD of locality " "means net of noise (real)^2"),
                               ("var_ratio_pooled_obs", "varRatioIndLocObs", 0, "",
                                "variance ratio: lidar SD pooled^2 / observed SD of locality means (real)^2"),
                               ("var_ratio_within_obs", "varRatioIndLocWithinObs", 0, "",
                                "variance ratio: lidar SD within recording^2 / observed SD of "
                                "locality means (real)^2")):
        e = IV[k]
        add_ci(nm, e["value"], e["ci95"][0], e["ci95"][1], nd, u, desc + " [bootstrap over recordings and logs]",
               sign=False)
    add("lidarSdN", IV["n"], 0, "tracks", "lidar tracks in the SD between pedestrians")
    add("lidarSdRecordings", IV["recordings"], 0, "recordings and logs", "recordings (Waymo) and logs (Argoverse "
        "2) of those tracks")
    add("lidarSdRecordingsMulti", IV["recordings_multi"], 0, "recordings and logs",
        "of those with at least two tracks (within-recording SD)")
    add("lidarSdBoot", IV["bootstrap"], 0, "resamples", "bootstrap resamples (calibration's count)")
    add("trueSdSpeedReal", IV["sd_loc_real_true"], 3, "m/s", "crossing speed: SD of locality means net of "
        "noise / common-shift constant")
    FS = IV["variance_share_sensitivity"]
    for k, nm in (("track", "Track"), ("video", "Video"), ("locality", "Locality"), ("country", "Country")):
        add(f"vsSpeed{nm}Scaled", 100 * FS["shares_scaled"][k], 1, "%",
            f"crossing speed: variance share of {k}, between-segment components x (within-segment / between-segment "
            f"constant)^2 (sensitivity)")
    add("vsSpeedScaledMaxMove", FS["max_move_pp"], 1, "percentage points",
        "largest change of a variance share under that scaling")
    add("vsSpeedScaleFactor", FS["factor"], 2, "", "(within-segment constant / between-segment constant)^2")
    add("lidarErrVarOverTrackVar", FS["lidar_var_err_over_crowd_track_var"], 2, "",
        "lidar error variance (1 - r^2 of single estimates) / CROWD track variance component (both as estimated)")
    # largest upper CI end over the alternative-constant columns of the calibration table (all but the primary)
    values.topic = "City size and crossing speed under alternative conversion constants"
    ALTC = {"lidarratio": "lidar ratio only", "dashcam": "dashcam response alone", "roadrule": "road-rule picks",
            "waymo": "Waymo alone", "av2": "Argoverse 2 alone", "nocorr": "no correction"}
    cal_alt = [(100 * r[f"sens_{k}_share_hi"], f"{MN['P_speed']}, {SPN[r.spec]}", lab, k) for _,
               r in ROWS[(ROWS.measure == "P_speed") & ROWS.spec.isin(list(SPN))].iterrows() for k,
               lab in ALTC.items()]
    assert len(cal_alt) == 36
    v_, row_, col_, k_ = max(cal_alt)
    add("calSensMaxUp", v_, 1, "% of classic", "calibration table: largest upper 95 % CI end over "
        "the alternative-constant columns", "calculated in utils/city_size/main_results.py")
    add("calSensMaxUpRow", 0, text=row_, desc="row of calSensMaxUp",
        source="calculated in utils/city_size/main_results.py")
    add("calSensMaxUpCol", 0, text=col_, desc="column (constant) of calSensMaxUp",
        source="calculated in utils/city_size/main_results.py")
    _AL = R["calibration"]["common_shift"]["alternatives"]
    add("calSensMaxUpConst", R["calibration"]["average_derivative"] if k_ == "nocorr"
        else _AL[{"lidarratio": "lidar_ratio"}.get(k_, k_)]["value"], 2, "", "constant of that column",
        "calculated in utils/lidar/conversion.py")
    # hundredfold (1e5 against 1e7): classic and our pooled GHSL estimate, linear in log10 population
    values.topic = "Difference between cities of 100,000 and 10 million"
    add("classicHundredfoldMs", 2 * R["literature"]["classic_fts_per_tenfold"] * 0.3048, 3, "m/s",
        "classic relation: difference 100,000 vs 10 million", "calculated in utils/city_size/main_results.py")
    add("classicHundredfoldPct", 2 * R["classic_pct_per_tenfold_at_mean"], 1, "% of mean speed",
        "classic relation: difference 100,000 vs 10 million, % of our mean speed",
        "calculated in utils/city_size/main_results.py")
    for M in T:
        r = ROWS[(ROWS.measure == M) & (ROWS.spec == "pooled_ghsl")].iloc[0]
        if M == "P_speed":
            add_ci(f"hundredfold{T[M]}Pct", 2 * r.real_pct, 2 * r.real_pct_lo, 2 * r.real_pct_hi, 2,
                   "% of mean (real)", "crossing speed: primary estimate (GHSL, pooled) of the difference "
                   "100,000 vs 10 million", "calculated in utils/city_size/main_results.py")
        else:
            add_ci(f"hundredfold{T[M]}Pct", 2 * r.pct, 2 * r.pct_lo, 2 * r.pct_hi, 2, "% of mean step frequency",
                   f"{D[M]}: primary estimate (GHSL, pooled) of the difference 100,000 vs 10 million",
                   "calculated in utils/city_size/main_results.py")
            eps = R["literature"]["eps_lit"]
            add_ci(f"hundredfold{T[M]}SpeedPct", 100 * (10 ** (2 * r.beta * eps) - 1),
                   100 * (10 ** (2 * r.beta_lo * eps) - 1), 100 * (10 ** (2 * r.beta_hi * eps) - 1), 2,
                   "% of speed (literature elasticity)", f"{D[M]}: same difference in speed terms (exponent "
                   f"x {eps:.2f})", "calculated in utils/city_size/main_results.py")
    # classes: largest |deviation| among classes with >= 20 localities; smallest class
    values.topic = "Classes of city size"
    for M, cl in R2["classes"].items():
        big = [c for c in cl if c["n"] >= 20]
        m_ = max(big, key=lambda c: abs(c["pct"]))
        add(f"cls{T[M]}MaxDevPct", abs(m_["pct"]), 1, "% of mean" + (" (real)" if M == "P_speed" else ""),
            f"{D[M]}: largest absolute deviation of a class mean (classes with >= 20 localities)")
        add(f"cls{T[M]}MaxDevClass", 0, text=m_["class"], desc=f"{D[M]}: class of that deviation")
        add(f"cls{T[M]}SmallestN", min(c["n"] for c in cl), 0, "localities",
            f"{D[M]}: localities in the smallest class")
    # companion field range (grey band in the validation figure)
    values.topic = "Companions and crowding"
    add("fieldCompGorrini", 100 * (1.127 / 1.354 - 1), 1, "%", "companion slowdown, Gorrini et al. 2017 (Milan, "
        "dyads 1.127 vs singles 1.354 m/s, crossing phase)", "the named publications", sign=True)
    add("fieldCompMoussaidLow", -3, 0, "%", "companion slowdown, Moussaid et al. 2010 PLoS ONE 5 e10047: pair "
        "vs single at " "0.03 ped/m2 (about 0.04 m/s, from their fitted lines)", "the named publications", sign=True)
    add("fieldCompMoussaidHigh", -7, 0, "%", "companion slowdown, Moussaid et al. 2010: pair vs single at 0.25 "
        "ped/m2 (about 0.08 m/s, from their fitted lines)", "the named publications", sign=True)
    add("fieldCompBandLower", -17, 0, "%", "lower edge of the field band in the validation figure (Gorrini et "
        "al. 2017, -16.8 %)", "the named publications", sign=True)
    add("fieldCompBandUpper", -3, 0, "%", "upper edge of the field band in the validation figure (Moussaid et "
        "al. 2010, low density)", "the named publications", sign=True)
    values.topic = "Agreement of the two measures"
    cf = R2["cross_vs_foot"]
    add_ci("sfCrossVsFootPct", cf["pct"], cf["pct_lo"], cf["pct_hi"], 2, "%",
           "step frequency of crossers relative to footpath walkers, same localities (mean of locality % differences; "
           "CI clustered by country)")
    add("sfCrossVsFootN", cf["n"], 0, "localities", "localities with >= 50 tracks of both")
    add("sfCrossVsFootCty", cf["countries"], 0, "countries", "countries of those")

    # ================================================================== tables

    # region and income group
    L = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Crossing speed} & \multicolumn{2}{c}{Step "
         r"freq., crossers} & \multicolumn{2}{c}{Step freq., footpaths} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Group & Localities & Countries & $\geq$50 & Tracks " r"& $\geq$50 & Tracks & $\geq$50 & Tracks \\",
         r"\midrule"]
    ORDER = {"continent": ["Africa", "Asia", "Europe", "North America", "Oceania", "South America"],
             "income": ["Low", "Lower-middle", "Upper-middle", "High", "Not classified"]}
    for dim, lab in (("continent", "World region"), ("income", "Income group$^{a}$")):
        L.append(r"\multicolumn{9}{l}{\textit{" + lab + r"}} \\")
        rows = {r["group"]: r for r in R2["sample_by_region"][dim]}
        for g in ORDER[dim]:
            if g not in rows:
                continue
            r = rows[g]
            L.append(f"{g} & {i0(r['localities'])} & {i0(r['countries'])} & " + " & ".join(
                f"{i0(r[f'loc50_{M}'])} & {i0(r[f'tracks_{M}'])}" for M in T) + r" \\")
        if dim == "continent":
            L.append(r"\addlinespace")
    L.append(r"\midrule")
    L.append(f"All & {i0(R2['data']['localities'])} & {i0(R2['data']['countries'])} & " + " & ".join(
        f"{i0(R[M]['localities_50'])} & {i0(R[M]['tracks_after_drive_limit'])}" for M in T) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    values.table(
        "sample_by_region", L, "Localities with analysable footage, their countries, and per measure the localities "
        "with at least 50 tracks and the tracks after the drive limit (all localities). World region "
        "as in the locality mapping (continent). (a) Income group: World Bank country classification by income for "
        "fiscal year 2025 (2023 GNI per head, Atlas method); not classified: " +
        ", ".join(R2["income_unclassified_countries"]) + ".")

    # robustness
    ORD = [("thr30", "At least 30 tracks"), ("thr50", "At least 50 tracks (main)"), ("thr100", "At least 100 tracks"),
           ("mixed", "Crossing-level mixed model"), ("density", "GHSL density instead of population"),
           ("no_suburbs", "Without suburbs"), ("below_classic_pooled", "Below CLASSICM, pooled$^{b}$"),
           ("below_classic_within", "Below CLASSICM, within country$^{b}$"),
           ("below1m_pooled", "Below 1 million, pooled$^{b}$"),
           ("below1m_within", "Below 1 million, within country$^{b}$"),
           ("quadratic", "Quadratic term$^{c}$"), ("composition", "Composition-adjusted$^{d}$"),
           ("day_alone_pooled", "Daytime, walking alone, pooled$^{e}$"),
           ("day_alone_within", "Daytime, walking alone, within country$^{e}$"),
           ("channel_pooled", "Within channel$^{f}$"), ("channel_within", "Within channel and country$^{f}$"),
           ("stature_without", "Localities with national height, pooled$^{g}$"),
           ("stature_with", "With national mean height$^{g}$"),
           ("temp_adj_pooled", "With annual mean temperature, pooled$^{h}$"),
           ("temp_adj_within", "With annual mean temperature, within country$^{h}$"),
           ("between_ghsl", "Between countries, GHSL$^{i}$"), ("between_map", "Between countries, mapping$^{i}$"),
           ("iv_ghsl_by_map", "GHSL instrumented by mapping$^{j}$"),
           ("iv_map_by_ghsl", "Mapping instrumented by GHSL$^{j}$")]
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule", r" & \multicolumn{2}{c}{Crossing speed$^{a}$} "
         r"& \multicolumn{2}{c}{Step " r"frequency, crossers} & \multicolumn{2}{c}{Step frequency, footpaths} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Row & $n$ & \% per tenfold & $n$ & \% per "
         r"tenfold & $n$ & \% per tenfold \\", r"\midrule"]
    CM = R2["classic_max_pop"]
    WEATHER = ("the stored tables hold no weather or road-surface variable, so dry conditions cannot be required."
               if not R2["weather_columns"] else "dry conditions not required (columns " +
               ", ".join(R2["weather_columns"]) + ").")
    ST = R2["stature"]
    HT = ("height coefficient in % of the mean per 10 cm: " + "; ".join(
        f"{D[M]} {ci(ST[M]['height_per_10cm_pct'], ST[M]['height_per_10cm_pct_lo'], ST[M]['height_per_10cm_pct_hi'])}"
        for M in T) + f"; localities without a national height: {ST['P_speed']['localities_without_height']} "
        f"(crossing speed), {ST['sf_v2_crossers']['localities_without_height']} (step frequency, crossers), "
        f"{ST['sf_v2_footpath']['localities_without_height']} (footpaths)").replace("$-$", "-")
    CH = "; ".join(f"{D[M]}: {i0(R2['robustness'][M]['rows']['channel_pooled']['n_channels'])} channels" for M in T)
    for k, lab in ORD:
        lab = lab.replace("CLASSICM", f"{CM / 1e6:.0f} million")
        cells = []
        for M in T:
            r = R2["robustness"][M]["rows"].get(k)
            cells.append("-- & --" if r is None else
                         f"{i0(r.get('n_localities', 0))} & {ci(r['pct'], r['pct_lo'], r['pct_hi'])}")
        if k == "composition":
            L.append(r"\addlinespace")
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    values.table(
        "robustness", L, "Slope of the locality mean on log10 urban-centre population (GHSL) unless stated, "
        "in % of the measure's mean of locality means (at least 50 tracks) per tenfold population, 95 % CI clustered "
        "by country. (a) Speed in real units (as estimated / between-segment constant, the lidar average "
        "derivative times the model's response to a change shared by every pedestrian of a segment on the dashcam "
        "tracks over its response to a change of one track on the lidar tracks; its uncertainty carried). Mixed "
        "model: crossing level, random intercepts for country, locality and video (ML). Density: per tenfold density. "
        "Without suburbs: localities sharing an urban centre with a larger locality left out. (d) Exploratory: "
        "with eight standardised composition covariates (crossings per footage hour, reliable share, night share, "
        "share above 30 fps, box height, crowding, upload year, channels). (i) Country means of locality means "
        "on the country mean of log10 population; n = countries. (j) Sensitivity only: the two population "
        "figures are not one quantity with independent errors (speed also depends on their log difference), "
        "so these rows do not correct for attenuation; bootstrap CI (2,000 country "
        "resamples), speed with the between-segment constant at its point value. (b) Localities "
        "with a GHSL population below " f"{CM / 1e6:.0f} million, the population range of the classic study, and "
        "below 1 million. "
        "(c) Coefficient of the squared centred log10 population added "
        "to the pooled GHSL model, in % of the mean per (tenfold)$^2$. (e) Exploratory, added after "
        "the main results: the "
        "conditions of the classic study, tracks filmed in daylight (time of day of the segment) of pedestrians with "
        "nobody near them (loose companion rule), localities with at least 50 such tracks; " + WEATHER +
        " Footpath walkers have no companion classification, so this row is given for crossing speed and the step "
        "frequency of crossers only. (f) Exploratory, added after the main results: locality-by-channel means of the "
        "localities of the main row on log10 population with channel fixed effects (and country fixed effects), "
        "channels that filmed at least two of those localities (" + CH + "); n = localities. (g) Exploratory, "
        "added after the main results: the pooled GHSL row on the localities whose country has a mean adult height "
        "(2019, mean of men and women), without and with the centred national height as a covariate; " + HT +
        ". Rows within country are not affected by a national covariate. (h) Exploratory, added after the main "
        "results: the GHSL row with the centred annual mean 2 m air temperature of the locality as a covariate "
        "(NASA POWER climatology 2001-2025), pooled and within country; temperature correlates with population "
        "(Pearson r " + ", ".join(f"{R2['temperature'][M]['corr_t_lpop']:+.2f}" for M in T) + " for the three "
        "measures).")

    # national stature (exploratory, added after the main results)
    values.topic = "National stature and pace"
    HS = "reference_data/height_data.csv; calculated in utils/city_size/robustness.py"
    for M in T:
        st_ = R2["stature"][M]
        p = f"stature{T[M]}"
        add_ci(f"{p}HeightPct", st_["height_per_10cm_pct"], st_["height_per_10cm_pct_lo"],
               st_["height_per_10cm_pct_hi"], 2, "% of mean per 10 cm" + (" (real)" if M == "P_speed" else ""),
               f"{D[M]}: coefficient of national mean height in the pooled GHSL row, per 10 cm", HS)
        add(f"{p}Corr", st_["corr_height_lpop"], 2, "", f"{D[M]}: Pearson correlation of national mean height with "
            f"log10 GHSL population over the localities of the main row with a height", HS, sign=True)
        add(f"{p}Spearman", st_["spearman_height_lpop"], 2, "", f"{D[M]}: Spearman correlation of national mean "
            f"height with log10 GHSL population over the same localities", HS, sign=True)
        add(f"{p}Dropped", st_["localities_without_height"], 0, "localities",
            f"{D[M]}: localities of the main row whose country has no mean height", HS)
        add(f"{p}DroppedCountries", len(st_["countries_without_height"]), 0, "countries",
            f"{D[M]}: countries of the main row without a mean height ({', '.join(st_['countries_without_height'])})",
            HS)
        add(f"{p}MeanCm", st_["height_mean_cm"], 1, "cm", f"{D[M]}: mean of the national height over the "
            f"localities (the centre of the covariate)", HS)

    # equivalence of each main row with no relation (TOST against +-margin of the classic relation)
    values.topic = "Equivalence tests of the main rows"
    EQ = R2["equivalence"]
    EQR = pd.DataFrame(EQ["rows"])
    SPK = {"pooled_ghsl": "PoolGhsl", "pooled_map": "PoolMap", "within_ghsl": "WithinGhsl",
           "within_map": "WithinMap", "gdp_ghsl": "GdpGhsl", "gdp_map": "GdpMap"}
    SPL = {"pooled_ghsl": "GHSL, pooled", "pooled_map": "Mapping, pooled", "within_ghsl": "GHSL, within country",
           "within_map": "Mapping, within country", "gdp_ghsl": "GHSL, with GDP per head",
           "gdp_map": "Mapping, with GDP per head"}
    add("equivMarginPct", EQ["margin"], 0, "% of classic", "equivalence margin: +- this share of the classic "
        "relation (set by after the main results)", "setting in utils/city_size/robustness.py")
    for r in EQR.itertuples():
        nm = f"equiv{T[r.measure]}{SPK[r.spec]}" + ("Lidar" if r.elasticity == "lidar" else "")
        el = "" if r.elasticity == "speed" else f", elasticity {r.elasticity}"
        add(f"{nm}LoNinety", r.lo90, 1, "% of classic", f"{D[r.measure]}, {r.spec}{el}: share of the classic "
            "relation, 90 % interval lower", sign=True)
        add(f"{nm}HiNinety", r.hi90, 1, "% of classic", f"{D[r.measure]}, {r.spec}{el}: share of the classic "
            "relation, 90 % interval upper", sign=True)
        add(f"{nm}CINinety", r.share, 1, "% of classic", f"{D[r.measure]}, {r.spec}{el}: share of the classic "
            "relation with 90 % interval", text=f"{r.share:+.1f} [{r.lo90:+.1f}, {r.hi90:+.1f}]")
        add(f"{nm}MinMargin", r.min_margin, 1, "% of classic", f"{D[r.measure]}, {r.spec}{el}: smallest symmetric "
            "margin with equivalence at alpha 0.05 (max |90 % end|)")
        add(f"{nm}Pass", int(r.passes), 0, "", f"{D[r.measure]}, {r.spec}{el}: equivalent within +-"
            f"{EQ['margin']:.0f} % (1 yes, 0 no)", text="yes" if r.passes else "no")
    for tg, sel in (("", EQR.elasticity != "lidar"), ("Lidar", EQR.elasticity != "lit")):
        e_ = EQR[sel].reset_index(drop=True)
        el = ("literature elasticity" if tg == "" else "lidar elasticity") + " for step frequency"
        add(f"equivRowsN{tg}", len(e_), 0, "rows", f"main rows tested for equivalence ({el})")
        add(f"equivPassN{tg}", int(e_.passes.sum()), 0, "rows", f"main rows equivalent within +-{EQ['margin']:.0f} "
            f"% of the classic relation ({el})")
        add(f"equivAllPass{tg}", int(e_.passes.sum()), 0, "rows", f"main rows equivalent / rows tested ({el})",
            text=f"{int(e_.passes.sum())}/{len(e_)}")
        i = e_.min_margin.idxmax()
        add(f"equivMinMarginMax{tg}", e_.min_margin[i], 1, "% of classic", f"largest over the main rows of the "
            f"smallest margin with equivalence ({el})")
        add(f"equivMinMarginMax{tg}Row", 0, text=f"{MEAS_N[e_.measure[i]]}, {SPL[e_.spec[i]]}",
            desc=f"row of equivMinMarginMax{tg}")
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Speed; literature elasticity$^{a}$} "
         r"& \multicolumn{2}{c}{Lidar elasticity$^{a}$} & \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Measure & Row & $n$ & Share, 90 \% interval & Smallest margin & Share, 90 \% interval & "
         r"Smallest margin & Equivalent$^{b}$ \\", r"\midrule"]
    for M in T:
        for sk in SPK:
            a = EQR[(EQR.measure == M) & (EQR.spec == sk)].set_index("elasticity")
            first = a.iloc[0]
            cells = [f"{ci(first.share, first.lo90, first.hi90, 1)}", f"{first.min_margin:.1f}"]
            if "lidar" in a.index:
                b = a.loc["lidar"]
                cells += [f"{ci(b.share, b.lo90, b.hi90, 1)}", f"{b.min_margin:.1f}"]
                ok = "/".join("yes" if v else "no" for v in (first.passes, b.passes))
            else:
                cells += ["--", "--"]
                ok = "yes" if first.passes else "no"
            L.append(f"{MEAS_N[M].capitalize() if sk == 'pooled_ghsl' else ''} & {SPL[sk]} & "
                     f"{i0(first.n_localities)} & " + " & ".join(cells) + f" & {ok} \\\\")
        if M != "sf_v2_footpath":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    values.table(
        "equivalence", L, "Equivalence of each main row of the city-size table with no relation: share of the "
        "classic relation (% of its slope) with the 90 % interval from the draws behind the table's shares; two "
        "one-sided tests at alpha 0.05 against a margin of +-" f"{EQ['margin']:.0f} % of the classic relation (a "
        "relation half as steep as the classic one), a margin set by after the main results "
        "(exploratory). Smallest margin: the smallest symmetric margin at which equivalence holds (largest absolute "
        "end of the 90 % interval). (a) Crossing speed in real units (between-segment constant, its uncertainty "
        "carried), in the first pair of columns; step frequency converted to speed terms with the literature and "
        "with the lidar elasticity. (b) Within the margin (step frequency: literature/lidar).")

    # temperature as a positive control (exploratory, added after the main results)
    values.topic = "Temperature and pace"
    TS = "reference_data/locality_temperature.csv; calculated in utils/city_size/robustness.py"
    TN = {"annual_pooled": "AnnPool", "annual_within": "AnnWithin", "upload_month_pooled": "UploadPool",
          "upload_month_within": "UploadWithin"}
    TT = R2["temperature"]
    for M in T:
        t_ = TT[M]
        p = f"temp{T[M]}"
        for k, nm in TN.items():
            r = t_[k]
            add_ci(f"{p}{nm}Pct", r["pct"], r["pct_lo"], r["pct_hi"], 2, "% of mean per 10 degrees C" +
                   (" (real)" if M == "P_speed" else ""), f"{D[M]}: temperature row {k}, slope per 10 degrees C", TS)
            add(f"{p}{nm}P", r["p_one_sided"], 4, "", f"{D[M]}: temperature row {k}, one-sided p (negative slope "
                "predicted)", TS, text=("<0.0001" if r["p_one_sided"] < 1e-4 else f"{r['p_one_sided']:.4f}"))
            add(f"{p}{nm}N", r["n_localities"], 0, "localities", f"{D[M]}: temperature row {k}, localities", TS)
            add(f"{p}{nm}Countries", r["n_countries"], 0, "countries", f"{D[M]}: temperature row {k}, countries", TS)
        for k, nm, u in (("t_min", "Min", "degrees C"), ("t_max", "Max", "degrees C"),
                         ("t_median", "Median", "degrees C")):
            add(f"{p}{nm}", t_[k], 1, u, f"{D[M]}: annual mean temperature of the main-row localities, {k[2:]}", TS)
        add(f"{p}CorrPop", t_["corr_t_lpop"], 2, "", f"{D[M]}: Pearson correlation of annual mean temperature with "
            "log10 GHSL population over the main-row localities", TS, sign=True)
        add(f"{p}UploadShare", 100 * t_["tracks_with_upload_month"], 1, "%", f"{D[M]}: share of tracks with an "
            "upload month", TS)
    # crowding and city size (descriptive, added after the main results)
    values.topic = "Crowding and city size"
    CP = R2["crowding_population"]
    CS = "calculated in utils/city_size/robustness.py (crowding and city size)"
    add("crowdPopCorr", CP["corr_lcrowd_lpop"], 2, "", "crossing-speed localities of the main row: Pearson "
        "correlation of the locality mean of log10 pedestrians per minute of footage with log10 GHSL population", CS,
        sign=True)
    add_ci("crowdPopSlope", CP["slope"], CP["lo"], CP["hi"], 2, "log10 persons/min per log10 population",
           "slope of the locality mean of log10 pedestrians per minute on log10 GHSL population, 95 % CI clustered "
           "by country", CS)
    add("crowdPopN", CP["n_localities"], 0, "localities", "localities in the crowding and city size calculation", CS)
    cl_ = R2["controls"]["P_speed"]["rows"]["crowding_locality"]["pct"]
    add("crowdPopImpliedPct", CP["slope"] * cl_, 2, "% of mean per tenfold population (real)",
        "change in crossing speed per tenfold population expected through crowding alone: the slope of crowding on "
        "population times the within-locality crowding effect (real units, per tenfold pedestrians per minute)", CS,
        sign=True)
    add("tempSupport", int(TT["P_speed"]["annual_pooled"]["p_one_sided"] < 0.05), 0, "",
        "temperature control, decision rule of the protocol: crossing speed, pooled, one-sided p < 0.05 "
        "(1 support, 0 no support)", TS,
        text="yes" if TT["P_speed"]["annual_pooled"]["p_one_sided"] < 0.05 else "no")
    L = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Crossing speed$^{a}$} & \multicolumn{3}{c}{Step frequency, crossers} & "
         r"\multicolumn{3}{c}{Step frequency, footpaths} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Row & $n$ & \% per 10\,$^{\circ}$C & $P$ & $n$ & \% per 10\,$^{\circ}$C & $P$ & $n$ & "
         r"\% per 10\,$^{\circ}$C & $P$ \\", r"\midrule"]
    TLABS = {"annual_pooled": "Annual mean, pooled", "annual_within": "Annual mean, within country",
             "upload_month_pooled": "Upload month$^{b}$, pooled", "upload_month_within": "Upload month$^{b}$, within "
             "country"}
    for k, lab in TLABS.items():
        cells = []
        for M in T:
            r = TT[M][k]
            pv = "$<$0.0001" if r["p_one_sided"] < 1e-4 else f"{r['p_one_sided']:.4f}"
            cells.append(f"{i0(r['n_localities'])} & {ci(r['pct'], r['pct_lo'], r['pct_hi'])} & {pv}")
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    tsp = TT["P_speed"]
    values.table(
        "temperature", L, "Temperature as a positive control (exploratory, added after the main results; protocol "
        "written before the association was computed). Slope of the locality mean (localities of the main row) on "
        "the locality's mean 2 m air temperature (NASA POWER climatology 2001-2025, MERRA-2), in % of the measure's "
        "mean of locality means per 10 degrees C, 95 % CI clustered by country; p one-sided for the predicted "
        "negative slope (warmer places slower). Decision rule: support if p < 0.05 for crossing speed, pooled. "
        f"Annual mean temperature of the localities: {tsp['t_min']:.1f} to {tsp['t_max']:.1f} degrees C (crossing "
        f"speed). (a) Real units (between-segment constant, its uncertainty carried). (b) Normal temperature of the "
        "calendar month in which each video was uploaded, mean over the locality's tracks; the upload month is a "
        "proxy for the filming month.")

    # Bayes factor for no relation (exploratory, added after the main results)
    values.topic = "Bayes factors for no relation"
    BF = pd.DataFrame(R2["bayes_factor"]["rows"])
    SPK2 = {"pooled_ghsl": "PoolGhsl", "pooled_map": "PoolMap", "within_ghsl": "WithinGhsl",
            "within_map": "WithinMap", "gdp_ghsl": "GdpGhsl", "gdp_map": "GdpMap"}
    SPL2 = {"pooled_ghsl": "GHSL, pooled", "pooled_map": "Mapping, pooled", "within_ghsl": "GHSL, within country",
            "within_map": "Mapping, within country", "gdp_ghsl": "GHSL, with GDP per head",
            "gdp_map": "Mapping, with GDP per head"}

    def bfx(v):
        """BF01 as printed: one decimal from 1, two significant digits below."""
        return f"{v:.1f}" if v >= 1 else f"{v:#.2g}" if v >= 0.001 else "$<$0.001"

    for r in BF.itertuples():
        nm = f"bfZero{T[r.measure]}{SPK2[r.spec]}" + ("Lidar" if r.elasticity == "lidar" else "")
        el = "" if r.elasticity == "speed" else f", elasticity {r.elasticity}"
        add(nm, r.bf01, 1, "", f"{D[r.measure]}, {r.spec}{el}: BF01, no relation against a half-normal prior "
            "(scale 100 % of the classic relation)", text=bfx(r.bf01).replace("$<$", "<"))
        add(f"{nm}Half", r.bf01_half, 1, "", f"{D[r.measure]}, {r.spec}{el}: BF01, prior scale 50 %",
            text=bfx(r.bf01_half).replace("$<$", "<"))
        add(f"{nm}Se", r.se_share, 1, "% of classic", f"{D[r.measure]}, {r.spec}{el}: SE of the share (normal "
            "approximation)")
    for tg, sel in (("", BF.elasticity != "lidar"), ("Lidar", BF.elasticity != "lit")):
        b_ = BF[sel].reset_index(drop=True)
        el = ("literature" if tg == "" else "lidar") + " elasticity for step frequency"
        for col, sfx, sc in (("bf01", "", "100"), ("bf01_half", "Half", "50")):
            i = b_[col].idxmin()
            add(f"bfZeroMin{sfx}{tg}", b_[col][i], 1, "", f"smallest BF01 over the main rows, prior scale {sc} % "
                f"({el})", text=bfx(b_[col][i]).replace("$<$", "<"))
            j = b_[col].idxmax()
            add(f"bfZeroMax{sfx}{tg}", b_[col][j], 1, "", f"largest BF01 over the main rows, prior scale {sc} % "
                f"({el})", text=bfx(b_[col][j]).replace("$<$", "<"))
            add(f"bfZeroMax{sfx}{tg}Row", 0, text=f"{MEAS_N[b_.measure[j]]}, {SPL2[b_.spec[j]]}",
                desc=f"row of bfZeroMax{sfx}{tg}")
            add(f"bfZeroAboveThree{sfx}{tg}", int((b_[col] > 3).sum()), 0, "rows", f"main rows with BF01 > 3, prior "
                f"scale {sc} % ({el})")
            add(f"bfZeroMin{sfx}{tg}Row", 0, text=f"{MEAS_N[b_.measure[i]]}, {SPL2[b_.spec[i]]}",
                desc=f"row of bfZeroMin{sfx}{tg}")
    L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{3}{c}{Speed; literature elasticity$^{a}$} & "
         r"\multicolumn{3}{c}{Lidar elasticity$^{a}$} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         r"Measure & Row & $n$ & Share (SE) & BF$_{01}$, 100\% & BF$_{01}$, 50\% & Share (SE) & BF$_{01}$, 100\% & "
         r"BF$_{01}$, 50\% \\", r"\midrule"]
    for M in T:
        for sk in SPK2:
            a = BF[(BF.measure == M) & (BF.spec == sk)].set_index("elasticity")
            f_ = a.iloc[0]
            cells = [f"{f2(f_.share, 1)} ({f_.se_share:.1f})", bfx(f_.bf01), bfx(f_.bf01_half)]
            if "lidar" in a.index:
                b = a.loc["lidar"]
                cells += [f"{f2(b.share, 1)} ({b.se_share:.1f})", bfx(b.bf01), bfx(b.bf01_half)]
            else:
                cells += ["--", "--", "--"]
            L.append(f"{MEAS_N[M].capitalize() if sk == 'pooled_ghsl' else ''} & {SPL2[sk]} & "
                     f"{i0(f_.n_localities)} & " + " & ".join(cells) + r" \\")
        if M != "sf_v2_footpath":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    values.table(
        "bayes_factor", L, "Bayes factors for no relation with city size (exploratory, added after the main "
        "results), each main row of the city-size table. Normal approximation on the scale of the share of the "
        "classic relation: likelihood normal with the table's share and SE = width of its 95 % interval / 3.92; "
        "H0 share 0; H1 half-normal prior on positive shares (the classic direction) with scale 100 % of the "
        "classic relation, and 50 % as a sensitivity. BF01 > 1 favours no relation. (a) Crossing speed in real "
        "units in the first group of columns; step frequency converted to speed terms with the literature and the "
        "lidar elasticity.")

    # published studies (reference_data/pace_population_studies.csv)
    values.topic = "Published studies of walking speed and city size"
    PS = R2["published_studies"]
    LSRC = PS["source"]
    LT = pd.DataFrame(PS["rows"])
    WORDS = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
             "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
    TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]

    def macro_name(study_id):
        """litBornsteinSeventySix from bornstein1976: letters kept, each year as the words of its last two digits."""
        out = ""
        for part in re.findall(r"[a-z]+|\d+", study_id):
            if part.isdigit():
                n = int(part) % 100
                out += WORDS[n] if n < 20 else TENS[n // 10] + WORDS[n % 10]
            else:
                out += part.capitalize()
        return "lit" + out

    for r in LT.itertuples():
        nm = macro_name(r.study_id)
        desc = f"published study {r.study_id}: slope of walking speed on log10 population, % of mean per tenfold " \
               f"({r.value_type}; reuses the classic data: {r.reuses_bornstein_data})"
        if pd.notna(r.pct_per_tenfold_lo):
            add_ci(f"{nm}Pct", r.pct_per_tenfold, r.pct_per_tenfold_lo, r.pct_per_tenfold_hi, 1, "% per tenfold",
                   desc, LSRC)
        else:
            add(f"{nm}Pct", r.pct_per_tenfold, 1, "% per tenfold", desc + ", no interval", LSRC, sign=True)
        if pd.notna(r.n_places):
            add(f"{nm}Places", r.n_places, 0, "places", f"published study {r.study_id}: places", LSRC)
    ind = LT[(LT.reuses_bornstein_data == "no") & (LT.study_id != "bornstein1976")]   # later studies only
    add("litListed", PS["studies_listed"], 0, "studies", "rows of the table of published studies", LSRC)
    add("litN", len(LT), 0, "rows", "published rows with a slope in % per tenfold", LSRC)
    add("litIndependentN", len(ind), 0, "rows", "later published rows with a slope that do not reuse the classic "
        "data (the classic study itself not counted)", LSRC)
    for nm, i in (("Min", ind.pct_per_tenfold.idxmin()), ("Max", ind.pct_per_tenfold.idxmax())):
        add(f"lit{nm}", LT.pct_per_tenfold[i], 1, "% per tenfold", f"{nm.lower()} slope among the published rows "
            "that do not reuse the classic data", LSRC, sign=True)
        add(f"lit{nm}Row", 0, text=LT.study_id[i], desc=f"row of lit{nm}", source=LSRC)
    add("litMedianIndependent", float(ind.pct_per_tenfold.median()), 1, "% per tenfold", "median slope among the "
        "published rows that do not reuse the classic data", LSRC, sign=True)
    add("litClassicAtOwnMean", PS["classic_pct_at_own_mean"], 1, "% per tenfold", "classic relation in % of this "
        "study's mean crossing speed (the vertical line of the figure of published studies)",
        "calculated in utils/city_size/main_results.py", sign=True)
    L = [r"\begin{tabular}{lllrrrl}", r"\toprule",
         r"Study & Year & Basis & Places & Population & \% per tenfold & Reuses classic data \\", r"\midrule"]
    for r in LT.itertuples():
        pop = (f"{r.pop_min / 1e6:.2g}--{r.pop_max / 1e6:.3g} M" if pd.notna(r.pop_min) and pd.notna(r.pop_max)
               else "--")
        est = (ci(r.pct_per_tenfold, r.pct_per_tenfold_lo, r.pct_per_tenfold_hi, 1) if pd.notna(r.pct_per_tenfold_lo)
               else f2(r.pct_per_tenfold, 1))
        L.append(f"{r.study_id.replace('_', ' ')} & {r.year if isinstance(r.year, str) else r.year_order} & "
                 f"{str(r.value_type).replace('%', chr(92) + '%')} & "
                 f"{i0(r.n_places) if pd.notna(r.n_places) else '--'} & {pop} & {est} & {r.reuses_bornstein_data} "
                 r"\\")
    o, w = PS["own_primary"], PS["own_within"]
    L += [r"\midrule", f"This study, pooled (primary) & & crossing speed, real units & & & "
          f"{ci(o['real_pct'], o['real_pct_lo'], o['real_pct_hi'], 2)} & no \\\\",
          f"This study, within country & & crossing speed, real units & & & "
          f"{ci(w['real_pct'], w['real_pct_lo'], w['real_pct_hi'], 2)} & no \\\\", r"\bottomrule",
          r"\end{tabular}"]
    values.table(
        "published_studies", L, "Published slopes of walking speed on log10 population, % of each study's mean "
        "speed per tenfold population, as stored in reference_data/pace_population_studies.csv (reported, "
        "converted or derived from published place means; see its columns pct_basis and notes). Rows that reuse "
        "the data of the classic study are not independent of it. Population range in millions.")

    # lidar validation by dataset
    A = R["av2"]
    cw = A["compare"]
    tr = A["tests_rows"]

    def rci(v, c, nd=2):
        return ci(v, c[0], c[1], nd, sign=False)

    rows_lidar = [("Waymo", A["waymo"], cw["waymo"], "waymo"),
                  ("Argoverse 2, window (primary)", tr["window (primary)"], cw["av2_window"], "av2w"),
                  ("Argoverse 2, full frame", tr["full portrait"], cw["av2_full"], "av2f"),
                  ("Pooled (Waymo + window)", A["pooled"], cw["pooled_window"], "pool")]
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Dataset & $n$ & $r$ & Average derivative & Mean error (m\,s$^{-1}$) "
         r"& Step frequency $\rho$ ($n$) & Stature elasticity \\", r"\midrule"]
    for lab, t, c, _ in rows_lidar:
        sf = c["sf"]["v2"]
        L.append(f"{lab} & {t['n']} & {rci(t['r'], t['r_ci'])} & {rci(t['AD'], t['AD_ci'])} & "
                 f"{ci(t['mean_err'], *t['mean_err_ci'])} & {rci(sf['rho'], sf['rho_ci'])} ({sf['n_valid']}) "
                 f"& {ci(c['elasticity'], *c['elasticity_ci95'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    rt = A["rate20"]
    wp = A["waymo_position_vs_label"]
    values.table(
        "lidar_comparison", L, "Model estimate against lidar speed, CROWD detector picks associated with a lidar "
        "track; 95 % CI from 2,000 bootstrap resamples of logs or recordings. Average derivative: share-weighted "
        "OLS slopes in the lidar bins below 1.0, 1.0-1.8 and above 1.8 m/s. Mean error: estimate minus "
        "lidar. Step frequency: Spearman of the v2 value with lidar speed over its valid tracks. Stature "
        "elasticity: response of the log estimate to a 5 % change of all box-scale inputs (model perturbation). "
        "Frame rate: 20 Hz against 10 Hz, same pedestrian, median ratio of the speed "
        f"estimate {rt['rate20_window']['median_ratio']:.3f} [{rt['rate20_window']['ci'][0]:.3f}, "
        f"{rt['rate20_window']['ci'][1]:.3f}] (window, {rt['rate20_window']['n']} "
        f"tracks) and {rt['rate20_full']['median_ratio']:.3f} [{rt['rate20_full']['ci'][0]:.3f}, "
        f"{rt['rate20_full']['ci'][1]:.3f}] (full, {rt['rate20_full']['n']}); step frequency "
        f"{rt['rate20_sf_window']['median_ratio']:.3f} [{rt['rate20_sf_window']['ci'][0]:.3f}, "
        f"{rt['rate20_sf_window']['ci'][1]:.3f}] ({rt['rate20_sf_window']['n']}). "
        f"Reference speed from positions against Waymo's label velocity: per frame r {wp['frame_r']:.4f}, mean bias "
        f"{wp['frame_bias_mean']:+.3f} m/s ({wp['frames']:,} frames, {wp['tracks']:,} tracks).")

    # step-frequency definitions
    ca = src.csv("step_frequency/candidates.csv")

    def cand(q, m, o, dom, dur, h):
        c = ca[(ca.q.round(2) == round(q, 2)) & (ca.m == m) & (ca.octave == o) & (ca.dom == dom) & (ca.dur == dur) &
               (ca.h == h)]
        assert len(c) == 1
        return c.iloc[0]

    DEF = [("First definition", (9.81, 0.0, "v1", 1.0, 3.0, 0.08), "v1"),
           ("Chosen definition", (20.58, 0.10, "v1", 1.0, 3.0, 0.08), "v2"),
           ("strict", (20.58, 0.15, "v1", 1.5, 4.0, 0.10), "strict")]
    L = [r"\begin{tabular}{lrrr}", r"\toprule", r" & First definition & Chosen definition & Strict definition \\",
         r"\midrule", r"\multicolumn{4}{l}{\textit{Parameters}} \\"]
    cs = [cand(*p) for _, p, _ in DEF]
    for lab, fn in (("Peak quality $q$ (minimum)", lambda p, c: f"{p[0]:.2f}"), ("Band-edge margin (Hz)", lambda p,
                                                                                 c: f"{p[1]:.2f}"),
                    ("Peak dominance (minimum)", lambda p, c: f"{p[3]:.1f}"), ("Duration (s, minimum)", lambda p,
                                                                               c: f"{p[4]:.0f}"),
                    ("Box height (frame share, minimum)", lambda p, c: f"{p[5]:.2f}")):
        L.append(lab + " & " + " & ".join(fn(p, c) for (_, p, _), c in zip(DEF, cs)) + r" \\")
    L.append(r"\multicolumn{4}{l}{\textit{Criteria}} \\")
    for lab, fn in (("Synthetic, worst cell median error (\\%)",
                     lambda c: f"{100 * c.synth_worst_cell_medrelerr:.1f}"),
                    ("Waymo $\\rho$ with lidar speed ($n$)", lambda c: f"{c.waymo_rho:.2f} ({int(c.waymo_n)})"),
                    ("Vehicles valid, car / bus / truck (\\%)",
                     lambda c: f"{100 * c.fv_car:.1f} / {100 * c.fv_bus:.1f} " f"/ {100 * c.fv_truck:.1f}"),
                    ("Motorcycle riders valid (\\%)", lambda c: f"{100 * c.moto_rider_valid_rate:.1f}"),
                    ("Person low-edge density ratio", lambda c: f"{c.person_loR:.2f}")):
        L.append(lab + " & " + " & ".join(fn(c) for c in cs) + r" \\")
    L.append(r"\multicolumn{4}{l}{\textit{Valid tracks (riders left out)}} \\")
    for lab, col in (("Persons", "n_person_valid"), ("Crossers", "n_crossers_valid"),
                     ("Footpaths", "n_footpath_valid")):
        L.append(lab + " & " + " & ".join(i0(c[col]) for c in cs) + r" \\")
    L.append(r"\multicolumn{4}{l}{\textit{City size, \% per tenfold population (at least 50 tracks)}} \\")
    SPECROW = [("GHSL, pooled", "R1 primary: GHSL, >= 50, OLS clustered"),
               ("Mapping, pooled", "R6 mapping population (own sample)"),
               ("GHSL, within country", "R5 within country (country fixed effects)"),
               ("Mapping, within country", "A1 within country, " "mapping population (after plan)")]
    for meas, mlab in (("crossers", "crossers"), ("footpath", "footpaths")):
        for lab, rown in SPECROW:
            cells = []
            for _, _, tag in DEF:
                f_ = f"city_size/rows_sf_{tag}_{meas}.csv"
                if not src.exists(f_):
                    cells.append("not computed$^{a}$")
                    continue
                s = src.csv(f_)
                s = s[s.row == rown].iloc[0]
                mean_ = 100 * float(s.slope) / float(s.pct_of_mean_per_tenfold)
                cells.append(ci(float(s.pct_of_mean_per_tenfold), 100 * float(s.lo) / mean_, 100 * float(s.hi) /
                                mean_))
            L.append(f"{lab}, {mlab} & " + " & ".join(cells) + r" \\")
    L.append(r"\multicolumn{4}{l}{\textit{City size, first framework (mapping population; at least 30 crossers "
             r"or 100 footpath tracks)}} \\")
    for meas, mlab in (("crossers", "crossers"), ("other", "footpaths")):
        for spec, lab in (("primary: log10 population, OLS country-clustered", "Pooled"),
                          ("within-country (country random intercept)", "Within country")):
            cells = []
            for _, _, tag in DEF:
                t_ = src.csv(f"step_frequency/table_{tag}.csv")
                s = t_[(t_.measure == meas) & (t_.spec == spec)].iloc[0]
                cells.append(ci(s.pct, s.pct_lo, s.pct_hi))
            L.append(f"{lab}, {mlab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    values.table("step_frequency_definitions", L, "Three definitions of step frequency from the same spectra (864 "
                 "candidates screened). " "Criteria as written before any city-level value existed: synthetic error "
                 "at most 2 % in every cell, Waymo " "Spearman at least 0.31, vehicles valid at most 1 % (car, bus, "
                 "truck), no excess of person readings " "at the lower band edge (ratio at most 1). Amendment "
                 "(made before any locality value of any " "candidate existed): the criterion 'no pile-up of "
                 "valid vehicle nulls at the band edges' was dropped, because "
                 "no candidate of this family can meet it (a null spectrum falls with "
                 "frequency); all other criteria and the choice rule (most valid person tracks) stand. The first "
                 "definition failed the vehicle and edge criteria. Counts and criteria with riders left "
                 "out; the first " "definition as first used kept riders (valid crossers 235,975, footpaths "
                 "753,351). City-size rows: % of the mean per tenfold, 95 % CI clustered by country. (a) "
                 "Not computed: " "the v1 footpath first-definition footpath track table was not built for the "
                 "main framework; " "its first-framework rows are given below.")

    # positive controls
    CO = [("companion_primary", "Companion (primary rule)"), ("companion_strict", "Companion (strict rule)"),
          ("companion_loose", "Companion (loose rule)"), ("companion_vs_alone", "Companion against clearly alone"),
          ("companion_held", "Companion, box height and duration held"), ("crowding_video", "Crowding, within video"),
          ("crowding_locality", "Crowding, within locality")]
    L = [r"\begin{tabular}{lrrr}", r"\toprule",
         r"Control & Crossing speed$^{a}$ & Step frequency, crossers & Step frequency, footpaths \\", r"\midrule"]
    for k, lab in CO:
        cells = []
        for M in T:
            r = R2["controls"][M]["rows"].get(k)
            cells.append("--" if r is None else ci(r["pct"], r["pct_lo"], r["pct_hi"], 1))
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L.append(r"\addlinespace")
    for i in range(5):
        L.append(f"Crowding quintile {i + 1} (within locality) & " + " & ".join(
            f2(R2["controls"][M]["rows"]["crowding_quintiles"]["pct"][i], 2) for M in T) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    wcp = R2["waymo_companion"]["primary"]
    values.table("controls", L, "Effects in % of the measure's mean, crossing level, video fixed effects "
                 "(locality fixed " "effects where stated), 95 % CI clustered by video; crowding per tenfold persons "
                 "per minute; quintiles: " "mean demeaned value by quintile of within-locality crowding. Expected "
                 "direction (slower, " "lower step frequency) fixed beforehand; all rows one-sided p < 0.05 (largest: "
                 "footpath crowding " "within video, p 0.04). (a) Speed in real units: companion rows "
                 "(a contrast between pedestrians of one segment) / within-segment constant (lidar average derivative "
                 "x the model's response to a change of one track on the dashcam tracks over that on "
                 "the lidar tracks); " "crowding rows (crowding is one value per segment, and the model's context "
                 "is the segment, so they " "compare contexts) / common-shift constant. Companion rules: near in "
                 "at least " "70 % of frames, centre distance at most 1.0 box height, height ratio within "
                 "1.25, same direction " "(strict 90 %, 0.75, 1.15; loose 50 %, 1.5, 1.43, no direction). "
                 "Lidar check (Waymo, primary rule, " f"{wcp['accompanied']} accompanied of "
                 f"{wcp['accompanied'] + wcp['alone']}): model error accompanied minus alone "
                 f"{wcp['diff']:+.3f} m/s [{wcp['ci95'][0]:+.3f}, {wcp['ci95'][1]:+.3f}], so the control "
                 f"is not created by the " f"estimator; lidar speed accompanied {wcp['ref_speed_accompanied']:.2f} "
                 f"against alone " f"{wcp['ref_speed_alone']:.2f} m/s.")

    # income
    L = [r"\begin{tabular}{lrrr}", r"\toprule", r"GDP per head, \% per tenfold & Crossing speed & Step frequency, "
         r"crossers & Step frequency, footpaths \\", r"\midrule"]
    for k, lab in (("alone", "Alone"), ("population", "+ log$_{10}$ urban-centre population"),
                   ("stature", "+ national mean height"), ("valid_share", "+ valid (reliable) share"),
                   ("crowding", "+ crowding"), ("night_year", "+ night share and upload year"),
                   ("latitude", "+ absolute latitude"), ("continent", "+ continent"), ("all", "All together$^{a}$")):
        L.append(f"{lab} & " + " & ".join(ci(*(R2['income_rows'][M][k][("real_" if M == "P_speed" else "") + q]
                                               for q in ("pct", "pct_lo", "pct_hi")), 1) for M in T) + r" \\")
    L.append(r"\addlinespace")
    L.append("Country means, Spearman $\\rho$ ($n$) & " + " & ".join(
        f"{R2['income_rows'][M]['spearman_country']:.2f} ({R2['income_rows'][M]['n_countries_spearman']})"
        for M in T) + r" \\")
    L.append("Localities (alone) & " + " & ".join(i0(R2['income_rows'][M]['alone']['n']) for M in T) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    values.table(
        "income", L, "Slope of the locality mean on log10 GDP per head (PPP, 2021 international $, World Bank; "
        "IMF where missing) in % of the mean per tenfold, 95 % CI clustered by country; first framework (localities "
        "with at least 30 crossers or 100 footpath tracks, not required to be matched to an urban centre, so "
        "that their numbers differ from those of the robustness table; speed at least 50). Descriptive: the "
        "covariates "
        "are collinear with GDP per head. Crossing speed in real units: the difference between localities "
        "divided by the common-shift constant " f"({R['calibration']['common_shift']['value']:.2f}; its uncertainty "
        f"carried by log-normal draws), as in the table of city size and pace. "
        "(a) With all of the covariates above except continent.")

    # field comparison
    FM = (("P_speed", "Crossing speed"), ("sf_v2_crossers", "Step frequency, crossers"),
          ("sf_v2_footpath", "Step frequency, footpaths"))

    def pf(p):
        return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"

    L = [r"\begin{tabular}{lrrr}", r"\toprule", r"Measure & Places & Spearman $\rho$ [95 \% CI] & One-sided $p$ \\",
         r"\midrule", r"\multicolumn{4}{l}{\textit{Ranking of cities, 2006 (cities)}} \\"]
    for M, lab in FM:
        f = R2["field"][M]
        L.append(f"{lab} & {f['n']} & {ci(f['rho'], f['ci95'][0], f['ci95'][1], 2)} "
                 f"& {f['p_one_sided_positive']:.2f} \\\\")
    # Levine and Norenzayan 1999, pooled, and inside Levine's data
    for k, head in (("levine", r"Levine and Norenzayan, 1992--1995 (countries)$^{a}$"),
                    ("pooled", r"Both studies pooled, ranks within study$^{b}$")):
        L += [r"\addlinespace", f"\\multicolumn{{4}}{{l}}{{\\textit{{{head}}}}} \\\\"]
        for M, lab in FM:
            f = R2["field"][M][k]
            L.append(f"{lab} & {f['n']} & {ci(f['rho'], f['ci95'][0], f['ci95'][1], 2)} "
                     f"& {pf(f['p_one_sided_positive'])} \\\\")
    L += [r"\addlinespace", r"\multicolumn{4}{l}{\textit{Inside Levine and Norenzayan: their walking "
          r"speed against}} \\"]
    for k, lab in (("levine_field_vs_log10_population_mapping", "log$_{10}$ population of the city$^{c}$"),
                   ("levine_field_vs_log10_population_ghsl", "log$_{10}$ population of the urban centre (GHSL)$^{c}$"),
                   ("levine_field_vs_log10_gdp_ppp",
                    f"log$_{{10}}$ GDP per head, {LI['levine_gdp_year_used']}$^{{d}}$")):
        f = LI[k]
        L.append(f"{lab} & {f['n']} & {ci(f['rho'], f['ci95'][0], f['ci95'][1], 2)} "
                 f"& {pf(f['p_one_sided_positive'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    values.table("field_studies", L, f"Comparison with the 2006 ranking of {R2['field']['n_wiseman']} cities by the "
                 f"time pedestrians took to " "walk 60 ft (Wiseman 2006; signs set so that positive "
                 "= faster in both); " "localities matched by name, else by country (counts per measure in "
                 "the source files); Spearman with " "bootstrap 95 % CI over places (5,000), one-sided "
                 "permutation test of a positive relation (20,000). "
                 "Localities with at least 30 tracks (speed: after the drive limit). "
                 f"(a) Mean walking speed over 60 ft in {R2['field']['n_levine']} countries, measured 1992-1995 in "
                 f"the downtown " f"of named cities " "(Levine and Norenzayan 1999); matched to the "
                 "named city's locality (several " "named cities: mean of those with at least 30 tracks), else "
                 "the country mean. (b) Percentile ranks within " "each study, permutation within study, "
                 "bootstrap stratified by study. (c) Named city (several: mean of their "
                 "log10 populations). (d) PPP, constant 2021 international $, World Bank, in the rounded mean year of "
                 "measurement; Taiwan not in the series.")

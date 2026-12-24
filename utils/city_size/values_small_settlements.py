"""Values of utils/city_size/small_settlements.py: walking pace in settlements below 50,000 inhabitants (step frequency
from the box files of the added localities; crossing speed and step frequency from their video windows), the checks
made before the outcomes, the decision rules of both protocols, the exploratory analyses and the data of the figure of
pace against settlement size."""
import numpy as np

CLASS1 = {"[0k, 1k)": "UnderOneK", "[1k, 5k)": "OneToFiveK", "[5k, 20k)": "FiveToTwentyK",
          "[20k, 50k)": "TwentyToFiftyK", "[50k, 200k)": "FiftyToTwoHundredK", "[200k, 1M)": "TwoHundredKToOneM",
          "[1M, 5M)": "OneToFiveM", "[5M, inf)": "OverFiveM", "[0k, 5k)": "UnderFiveK"}
CLASS2 = {"<5k": "UnderFiveK", "5k-20k": "FiveToTwentyK", "20k-50k": "TwentyToFiftyK"}
WORDS2 = {"<5k": "below 5,000", "5k-20k": "5,000 to 20,000", "20k-50k": "20,000 to 50,000"}
POP = {"all": ("", "all valid walkers"), "other": ("Other", "walkers who are not box-rule crossers"),
       "crossers": ("Crossers", "box-rule crossers")}
MODEL1 = {"primary": ("", "primary model (least squares, country clusters)"),
          "i_mixed": ("Mixed", "mixed model (country, locality, video)"),
          "ii_localities_equal": ("LocEqual", "localities weighted equally"),
          "iii_within_countries": ("Within", "within countries"),
          "iv_covariates": ("Cov", "with covariates"), "v_daytime": ("Day", "daytime footage only")}
OUT1 = {"O2": ("SlopeBelowFiftyK", "slope below 50,000, % per tenfold"),
        "O3": ("SlopeToThreeM", "slope up to 3 million, % per tenfold"),
        "O4": ("SlopeAll", "slope over all sizes, % per tenfold")}
O6 = {"slope_below_50k": ("HingeBelow", "hinge model at 50,000: slope below, % per tenfold"),
      "slope_above_50k": ("HingeAbove", "hinge model at 50,000: slope above, % per tenfold"),
      "difference_above_minus_below": ("HingeDiff", ("hinge model at 50,000: slope above minus slope below, "
                                                     "% per tenfold"))}
ELAST = {"within_persons": ("WithinPersons", "2.17"), "between_crossers": ("BetweenCrossers", "3.40"),
         "between_non_crossers": ("BetweenOther", "8.88")}
MEASURE2 = {"crossing_speed": ("Speed", "crossing speed (production model)"),
            "crossing_speed_absolute_model": ("SpeedAbs", "crossing speed (absolute speed model)"),
            "step_frequency_footpath": ("SfFoot", "step frequency of footpath walkers"),
            "step_frequency_crossers": ("SfCross", "step frequency of crossers")}
MODEL2 = {"primary": ("", "least squares, country clusters"), "mixed": ("Mixed", "mixed model"),
          "within_countries": ("Within", "within countries"), "within_channel": ("Channel", "within channels"),
          "localities_equal": ("LocEqual", "localities weighted equally")}
REF2 = {"1M-5M": ("", "against 1 to 5 million"), ">=200k": ("RefCities", "against 200,000 or more")}


def add_small_settlement_values(values, res, log=print):
    source = "this run's analysis of the stored tables (results/full_run/small_settlements/)"

    def add(name, value, nd, desc, unit="", text=None, sign=False):
        values.add("small" + name, value, nd, unit, desc, source, sign, text)

    def add_ci(name, v, lo, hi, nd, desc, unit="%"):
        values.add_interval("small" + name, v, lo, hi, nd, unit, desc, source, True)

    s1, s2, ex = res["stage1"], res["stage2"], res["exploratory"]
    ch = res["checks"]
    # ---------------------------------------------------------------- checks before the outcomes
    values.topic = "Small settlements: checks before the outcomes"
    c = ch["comparability"]
    add("CompLocalities", c["localities"], 0, "localities with box-file and video-window step frequency compared",
        "localities")
    add("CompR", c["pearson_r"], 3, "Pearson r of locality mean step frequency, box files against video windows")
    add("CompDiff", c["mean_difference_pct"], 2, "mean difference, box files minus video windows", "%", sign=True)
    add("CompStop", int(c["stop"]), 0, "comparability stop rule met", text="no" if not c["stop"] else "yes")
    s = ch["same_detection_files"]
    add("SameFilesSegments", s["segments"], 0, "main-sample segments checked for identical detection files",
        "segments")
    add("SameFilesIdentical", s["identical"], 0, "of these identical on the file server", "segments")
    r = ch["reproduction"]["stored_exact"]
    add("ReproStored", r["stored_picks"], 0, "road-rule picks stored for the reproduction segments", "tracks")
    add("ReproNew", r["new_picks"], 0, "road-rule picks of the new run on the same segments", "tracks")
    add("ReproBoth", r["picked_in_both"], 0, "picked in both", "tracks")
    add("ReproValidBoth", r["valid_in_both"], 0, "with a valid speed in both", "tracks")
    add("ReproValidSame", 100 * r["validity_same_share"], 1, "same validity in both", "%")
    add("ReproMaxDiff", r["speed_max_abs_diff"], 4, "largest speed difference, valid in both", "m/s")
    add("ReproWithin", 100 * r["speed_share_within_0.01"], 1, "valid speeds within 0.01 m/s", "%")
    b = ch["same_box_rule_crossers"]
    add("BoxSegments", b["segments"], 0, "segments of the new localities below 50,000 in the video-window run",
        "segments")
    add("BoxIdentical", b["identical"], 0, "of these with the same box-rule crossers as the box-file pass", "segments")
    add("BoxCrossers", b["box_rule_ids_stage2"], 0, "box-rule crossers in these segments", "tracks")
    add("RoadPicks", b["road_rule_picks"], 0, "road-rule picks in these segments", "tracks")

    # ---------------------------------------------------------------- box files: step frequency
    values.topic = "Small settlements: step frequency from box files by settlement size"
    n = s1["counts"]
    add("ClassicPct", s1["classic_pct"], 3, "1976 relation in % of the main analysis's mean crossing speed per "
        "tenfold population", "%")
    add("ClassicMean", s1["classic_mean_speed"], 4, "mean crossing speed of the main analysis's localities", "m/s")
    add("ClassicLocalities", s1["classic_localities"], 0, "localities in that mean", "localities")
    add("PersonTracks", n["person_tracks"], 0, "person tracks with a settlement size (added and main localities)",
        "tracks")
    add("ValidNew", n["valid_new"], 0, "valid step-frequency readings, added localities", "tracks")
    add("ValidMain", n["valid_main"], 0, "valid step-frequency readings, main sample", "tracks")
    add("LocalitiesNew", n["localities_new"], 0, "added localities with a valid reading", "localities")
    add("CountriesNew", n["countries_new"], 0, "countries of these localities", "countries")
    add("Classes", len(s1["classes"]), 0, "size classes after the merge rule; reference " + s1["reference"],
        text=", ".join(s1["classes"]))
    for note in res["notes"]:
        log(f"Small settlements: {note}")
    for row in s1["valid_share"].itertuples():
        tag = CLASS1[row[1]]
        add("ValidShare" + tag, 100 * row.valid_share, 1, f"share of person tracks with a valid reading, {row[1]}",
            "%")
        add("ValidShareNoRiders" + tag, 100 * row.valid_share_without_riders, 1,
            f"the same without riders, {row[1]}", "%")
    R = s1["estimates"]
    for row in R.itertuples():
        if not isinstance(row.term, str) or not row.term:
            log(f"Small settlements: {row.population} | {row.model} | {row.outcome}: not estimable ({row.note})")
            continue
        ptag, pword = POP[row.population]
        mtag, mword = MODEL1[row.model]
        outcome = row.outcome.removeprefix("O5_")
        if outcome == "O1":
            name, word = "Class" + CLASS1[row.term], f"step frequency of class {row.term} against {s1['reference']}, %"
        elif outcome == "O6":
            name, word = O6[row.term]
        else:
            name, word = OUT1[outcome]
        name = "Step" + ptag + name + mtag
        add_ci(name, row.pct, row.pct_lo, row.pct_hi, 2, f"{word}; {pword}; {mword}")
        add(name + "N", row.tracks, 0, f"readings in that estimate ({row.localities} localities, {row.countries} "
            "countries)", "tracks")
        if outcome in ("O2", "O3", "O4", "O6") and row.population == "all":
            for key, (etag, eword) in ELAST.items():
                add_ci(name + "Share" + etag, getattr(row, f"share_1976_{key}"),
                       getattr(row, f"share_1976_{key}_lo"), getattr(row, f"share_1976_{key}_hi"), 1,
                       f"that slope as a share of the 1976 relation, elasticity {eword}")
    values.topic = "Small settlements: decision rules for step frequency from box files"
    d = s1["verdict"]
    for model, tag in (("primary", ""), ("iii_within_countries", "Within")):
        v, lo, hi = d["class_below_5000"][model]
        add_ci("StepBelowFiveK" + tag, v, lo, hi, 2, "step frequency below 5,000 (one class) against "
               f"{s1['reference']}, {MODEL1[model][1]}")
    add("RuleOneUpperBetweenCrossers", d["rule1_upper_share_between_crossers"], 1,
        "upper 95 % limit of the slope below 50,000 as a share of the 1976 relation, elasticity 3.40", "%")
    add("RuleOneUpperBetweenOther", d["rule1_upper_share_between_non_crossers"], 1,
        "the same, elasticity 8.88", "%")
    add("RuleTwoSlope", int(d["rule2_slower_by_slope"]), 0, "slope below 50,000 above zero, pooled and within "
        "countries", text="yes" if d["rule2_slower_by_slope"] else "no")
    add("RuleTwoClass", int(d["rule2_slower_by_class_below_5000"]), 0, "class below 5,000 slower, pooled and within "
        "countries", text="yes" if d["rule2_slower_by_class_below_5000"] else "no")
    add("StepVerdict", 1, 0, "decision for step frequency below 50,000 (box files)", text=d["rule"])
    add("DetectablePct", d["detectable_O2_pct_per_tenfold"], 2, "smallest slope below 50,000 detectable with 80 % "
        "power", "% per tenfold")
    for key, (etag, eword) in ELAST.items():
        add("DetectableShare" + etag, d[f"detectable_O2_share_1976_{key}"], 1,
            f"that slope as a share of the 1976 relation, elasticity {eword}", "%")
    add("Smod", np.nan, 0, "degree of urbanisation check and outcome by GHS-SMOD class", text=res["smod"])

    # ---------------------------------------------------------------- video windows below 50,000
    values.topic = "Small settlements: crossing speed and step frequency from video windows below 50,000"
    add("K", s2["K"], 4, "conversion constant K of speed differences (dashcam, common)")
    for key, val in s2["totals"].items():
        add("Window" + "".join(w.title() for w in key.split("_")), val, 0, f"video windows below 50,000: {key}")
    for row in s2["descriptive"].itertuples():
        tag = CLASS2[row[1]]
        add("PickedShare" + tag, 100 * row.picked_share, 1, f"box-rule crossers also picked by the road rule, "
            f"{WORDS2[row[1]]}", "%")
        add("ValidSpeedShare" + tag, 100 * row.valid_speed_share, 1,
            f"road-rule picks with a valid speed, {WORDS2[row[1]]}", "%")
    for row in s2["counts"].itertuples():
        if row.reference != "1M-5M" and row.cls != "reference":
            continue
        mtag, mword = MEASURE2[row.measure]
        rtag, rword = REF2[row.reference]
        cls = "Reference" + rtag if row.cls == "reference" else CLASS2.get(row.cls, row.cls)
        where = rword.replace("against ", "") if row.cls == "reference" else WORDS2.get(row.cls, row.cls)
        add(f"Win{mtag}{cls}N", row.n, 0, f"{mword}, {where}: readings ({row.localities} localities, "
            f"{row.countries} countries)", "tracks")
        add(f"Win{mtag}{cls}Mean", row.mean, 3, f"{mword}, {where}: mean", "m/s" if "speed" in row.measure else "Hz")
    E = s2["estimates"]
    for row in E.itertuples():
        mtag, mword = MEASURE2[row.measure]
        rtag, rword = REF2[row.reference]
        motag, moword = MODEL2[row.model]
        if row.outcome == "S1":
            name, word = CLASS2[row.term], f"class {WORDS2[row.term]} {rword}, %"
        else:
            name, word = "SlopeBelowFiftyK", "slope over settlement size below 50,000 and the reference, % per tenfold"
        name = f"Win{mtag}{name}{motag}{rtag}"
        add_ci(name, row.pct, row.pct_lo, row.pct_hi, 2, f"{mword}: {word}; {moword}")
        if row.measure == "crossing_speed":
            add_ci(name + "DivK", row.pct_div_K, row.pct_lo_div_K, row.pct_hi_div_K, 2,
                   "the same divided by K (estimate of the walking-speed difference)")
    values.topic = "Small settlements: decision rule for crossing speed below 50,000"
    add("CrossVerdict", 1, 0, "decision for crossing speed below 5,000 (video windows)", text=s2["rule"])

    # ---------------------------------------------------------------- exploratory
    values.topic = "Small settlements: exploratory analyses of step frequency (defined after the results)"
    five = "crowding, night, box height, segment rider share, upload year"
    for key, word in (("pooled", "pooled"), ("covariates", f"with five covariates ({five})"),
                      ("covariates_within", "with the five covariates, within countries"),
                      ("within_channel", "within channels (channel clusters)")):
        for grp, gword in (("village", "below 5,000"), ("town", "5,000 to 50,000")):
            v, lo, hi = ex[key][grp]
            tag = "".join(w.title() for w in key.split("_"))
            add_ci(f"Explore{tag}{grp.title()}", v, lo, hi, 2,
                   f"exploratory: step frequency {gword} against 200,000 or more, {word}")
    add("ExploreChannelsBoth", ex["channels_both"], 0, "exploratory: channels that film both settlements below 5,000 "
        "and of 200,000 or more", "channels")
    for cont, r in ex["continent"].items():
        tag = cont.replace(" ", "")
        for key, word in (("pooled", "pooled"), ("within", "within countries")):
            v, lo, hi = r[key]["village"]
            add_ci(f"Explore{tag}{key.title()}", v, lo, hi, 2,
                   f"exploratory: step frequency below 5,000 against 200,000 or more, {cont}, {word}")
    st = ex["sign_test"]
    add("ExploreSignCountries", st["countries"], 0, "exploratory: countries with at least 30 valid readings below "
        "5,000 and at 200,000 or more", "countries")
    add("ExploreSignSlower", st["slower"], 0, "exploratory: of these, slower below 5,000", "countries")
    add("ExploreSignP", st["p"], 4, "exploratory: two-sided sign test")
    for r in ex["deciles"].itertuples():
        add_ci(f"ExploreDecile{_word(r.decile)}", r.pct, r.pct_lo, r.pct_hi, 2,
               f"exploratory: mean of locality means (at least 10 readings), decile {r.decile} of settlement size "
               f"(median {r.S_median:,.0f}; {r.localities} localities), against 1 to 5 million")

    # ---------------------------------------------------------------- figure data
    values.topic = "Small settlements: data of the figure of pace against settlement size"
    log(("Figure of pace against settlement size (fig_settlement_size), differences in % from settlements"
         " of 1 to 5 million with 95 % intervals, against settlement size (log axis). a, walking-speed "
         "scale: crossing speed divided by K as an estimate of the difference in walking speed (open "
         "markers: video windows of the added localities below 50,000; filled markers: main sample from "
         "50,000; least squares, country clusters), the 15 places of the 1976 study relative to its "
         "places of 1 to 5 million, and the 1976 relation ({cp:.1f} % per tenfold of the main analysis's "
         "mean crossing speed) through the centre of the reference class. b, direct measures in their own"
         " units: step frequency of all valid walkers by size class (box files; % of mean step frequency)"
         " and crossing speed as measured (% of mean crossing speed; open and filled markers as in a). "
         "Grey band: reference class.").format(cp=s1["classic_pct"]))
    F = res["figure"]
    for series, tag in (("step_frequency_all_walkers", "Step"), ("crossing_speed_divided_by_K", "Speed")):
        for r in F[F.series == series].itertuples():
            ctag = CLASS1.get(r[2]) or CLASS2[r[2]]
            add(f"Fig{tag}{ctag}N", r.n, 0, f"figure, {series.replace('_', ' ')}, {r[2]}: readings ({r.localities} "
                f"localities, {r.countries} countries; median size {r.S_median:,.0f})", "tracks")


def _word(k):
    return ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"][k - 1]

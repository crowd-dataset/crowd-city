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

    add_shape_values(add, add_ci, values, res["shape"], log)
    add_worldpop_traffic_values(add, add_ci, values, res["worldpop"], res["traffic"], log)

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


SHAPE_MEASURE = {"step_frequency": ("Sf", "step frequency of all valid walkers (box files)"),
                 "crossing_speed": ("Speed", "crossing speed (video windows below 50,000, main sample above)")}
SHAPE_WEIGHT = {"pedestrians": ("Ped", "per pedestrian"),
                "localities": ("Loc", "localities weighted equally (means of localities with at least 10 readings)")}
SHAPE_MODEL = {"linear": "Linear", "quadratic": "Quad", "broken": "Broken", "step": "Step"}


def add_shape_values(add, add_ci, values, sh, log=print):
    """Values of utils/city_size/settlement_shape.py (exploratory, defined after both protocols' results)."""
    values.topic = "Small settlements: shape of the relation with settlement size (exploratory, after both protocols)"
    log("Shape of the relation with settlement size (exploratory, defined after both protocols' results): linear, "
        "quadratic, broken-stick and step models of log pace on log10 settlement size, country fixed effects, "
        "country-clustered intervals (conditional on the estimated breakpoint); compared by AIC and by leave-one-"
        "country-out cross-validation of within-country deviations. Slopes in % per tenfold; breakpoints in "
        "inhabitants, with a profile-likelihood interval (treats readings as independent, too narrow) and a "
        "bootstrap over countries.")
    pw = "% per tenfold"
    for m, (mt, mw) in SHAPE_MEASURE.items():
        r = sh[m]
        for w, (wt, ww) in SHAPE_WEIGHT.items():
            c, tag, word = r[w], f"Shape{mt}{wt}", f"exploratory shape, {mw}, {ww}"
            add(tag + "N", c["n"], 0, f"{word}: readings or localities in the fit", "rows")
            add(tag + "Countries", c["countries"], 0, f"{word}: countries", "countries")
            add(tag + "Localities", c["localities"], 0, f"{word}: localities", "localities")
            add_ci(tag + "LinearSlope", *c["linear"]["slope"], 2, f"{word}: linear model, slope", pw)
            q = c["quadratic"]
            add_ci(tag + "QuadSquare", *q["square"], 2, f"{word}: quadratic model, coefficient of the square", "%")
            add_ci(tag + "QuadSlopeOneK", *q["slope_1k"], 2, f"{word}: quadratic model, slope at 1,000", pw)
            add_ci(tag + "QuadSlopeOneM", *q["slope_1M"], 2, f"{word}: quadratic model, slope at 1 million", pw)
            for mo in ("broken", "step"):
                x, mtg = c[mo], tag + SHAPE_MODEL[mo]
                what = "breakpoint" if mo == "broken" else "threshold"
                add(mtg + "K", 10 ** x["k"], 0, f"{word}: {mo} model, estimated {what}", "inhabitants")
                for key, kw in (("k_lr", "Lr"), ("k_boot", "Boot")):
                    for i, end in enumerate(("Lo", "Hi")):
                        add(f"{mtg}K{kw}{end}", 10 ** x[key][i], 0, f"{word}: {mo} model, {what}, "
                            f"{'profile-likelihood' if kw == 'Lr' else 'country-bootstrap'} 95 % interval "
                            f"{'lower' if end == 'Lo' else 'upper'} end", "inhabitants")
                for name, lk in (("K", x["k"]), ("KBootLo", x["k_boot"][0]), ("KBootHi", x["k_boot"][1])):
                    add(f"{mtg}{name}Rounded", float(f"{10 ** lk:.1e}"), 0, f"{word}: {mo} model, {what}"
                        f"{'' if name == 'K' else ', country-bootstrap 95 % interval ' + name[-2:].lower() + ' end'}, "
                        "two significant figures", "inhabitants")
            b = c["broken"]
            add_ci(tag + "BrokenBelow", *b["below"], 2, f"{word}: broken stick, slope below the breakpoint", pw)
            add_ci(tag + "BrokenAbove", *b["above"], 2, f"{word}: broken stick, slope above the breakpoint", pw)
            add_ci(tag + "BrokenDiff", *b["difference"], 2, f"{word}: broken stick, slope above minus below", pw)
            add_ci(tag + "StepSize", *c["step"]["step"], 2, f"{word}: step model, step at the threshold", "%")
            for mo, mtg in SHAPE_MODEL.items():
                x = c[mo]
                add(f"{tag}{mtg}DeltaAic", x["d_aic"], 1, f"{word}: {mo} model, AIC minus the linear model's",
                    sign=True)
                add(f"{tag}{mtg}CvGain", x["cv_gain"], 3, f"{word}: {mo} model, leave-one-country-out "
                    "prediction error below the linear model's", "%", sign=True)
                add(f"{tag}{mtg}CvRsq", x["cv_r2"], 3, f"{word}: {mo} model, leave-one-country-out share of "
                    "within-country variance predicted", "%", sign=True)
            add(tag + "BestCv", 0, 0, f"{word}: model with the smallest cross-validated error", text=c["best_cv"])
            add(tag + "BestAic", 0, 0, f"{word}: model with the smallest AIC", text=c["best_aic"])
            for cut, ct in ((5e4, "FiftyK"), (2e5, "TwoHundredK")):
                v, lo, hi, n, g = r["above"][(w, cut)]
                add_ci(f"{tag}Above{ct}", v, lo, hi, 2, f"{word}: linear slope from {cut:,.0f} inhabitants up "
                       f"({n:,} rows, {g} countries)", pw)
        tag, word = f"Shape{mt}", f"exploratory shape, {mw}"
        add_ci(tag + "MixedLinear", *r["mixed_linear"], 2, f"{word}: mixed model (random intercepts for country, "
               "locality and video), linear slope", pw)
        mb = r["mixed_broken"]
        add(tag + "MixedBrokenK", 10 ** mb["k"], 0, f"{word}: mixed model, breakpoint fixed at the per-pedestrian "
            "estimate", "inhabitants")
        add_ci(tag + "MixedBrokenBelow", *mb["below"], 2, f"{word}: mixed model, slope below the breakpoint", pw)
        add_ci(tag + "MixedBrokenAbove", *mb["above"], 2, f"{word}: mixed model, slope above the breakpoint", pw)
        add_ci(tag + "LocEqualPooled", *r["localities_equal_pooled"], 2, f"{word}: localities weighted equally, "
               "pooled (no country effects), linear slope", pw)
        sm = r["size_measure"]
        add(tag + "UcdbRows", sm["ucdb_rows"], 0, f"{word}: rows of localities sized by GHS-UCDB", "rows")
        add(tag + "UcdbVillages", sm["ucdb_only"]["villages"], 0, f"{word}: rows below 5,000 when sized by GHS-UCDB "
            "only (urban centres start at 50,000)", "rows")
        v, lo, hi, n, g = sm["ucdb_slope_above_50k"]
        add_ci(tag + "UcdbAboveFiftyK", v, lo, hi, 2, f"{word}: GHS-UCDB sizes only, linear slope from 50,000 up, "
               "per pedestrian, within countries", pw)
        for key, kt in (("pooled", "Pooled"), ("within", "Within")):
            add_ci(f"{tag}ListedVillageDrop{kt}", *sm["listed"][key], 2, f"{word}: listed population as size for "
                   f"every locality, below 5,000 against 1 to 5 million, {key}", "%")
        add(tag + "ListedVsUcdbR", sm["listed_vs_ucdb_r"], 2, f"{word}: Pearson r of log listed population and "
            f"log GHS-UCDB population ({sm['listed_vs_ucdb_localities']:,} matched localities)")
        add(tag + "ListedVsUcdbRatio", sm["listed_vs_ucdb_median_ratio"], 2, f"{word}: median listed population "
            "over GHS-UCDB population, matched localities")
        inf = r["influence"]
        drops = (("base", "", "all rows"),
                 ("without_10_largest_villages", "NoTopVillages",
                  "without the 10 settlements below 5,000 with most rows"),
                 ("without_10_largest_village_channels", "NoTopChannels",
                  "without the 10 channels with most rows below 5,000 (all their rows)"))
        for key, kt, kw in drops:
            x = inf[key]
            for k2, kt2 in (("pooled", "Pooled"), ("within", "Within")):
                add_ci(f"{tag}VillageDrop{kt}{kt2}", *x[k2], 2, f"{word}: below 5,000 against 1 to 5 million, {kw}, "
                       f"{k2}", "%")
            add(f"{tag}VillageDrop{kt}Rows", x["villages"], 0, f"{word}: rows below 5,000, {kw}", "rows")
        add(tag + "TopVillagesShare", 100 * inf["largest_villages_share"], 1, f"{word}: share of rows below 5,000 "
            "in the 10 settlements with most rows", "%")
        add(tag + "TopChannelsShare", 100 * inf["largest_channels_share"], 1, f"{word}: share of rows below 5,000 "
            "from the 10 channels with most rows there", "%")
    for data, dt, dw in (("step_frequency_box_files", "Box", "step frequency of all valid walkers (box files)"),
                         ("step_frequency_v2_footpath", "Foot", "step frequency v2 of footpath walkers")):
        for key, kt, kw in (("pedestrians_all", "PedAll", "per pedestrian, all localities"),
                            ("pedestrians_main_like", "PedMain", "per pedestrian, main-analysis localities (main "
                             "sample, matched to an urban centre, >= 50 readings)"),
                            ("localities_all", "LocAll", "locality means, all localities with >= 10 readings"),
                            ("localities_main_like", "LocMain", "locality means, main-analysis localities")):
            for fe, ft, fw in (("", "", "pooled"), ("_within", "Within", "within countries")):
                v, lo, hi, n, nl = sh["reconcile"][data][key + fe]
                add_ci(f"ShapeReconcile{dt}{kt}{ft}", v, lo, hi, 2, f"exploratory: {dw}, {kw}, {fw}, linear slope; "
                       f"{n:,} readings, {nl:,} localities", pw)


RADIUS_WORD = {2: "Two", 5: "Five", 10: "Ten"}
CLASS_WORD = ["UnderFiveK", "FiveToFiftyK", "FiftyToTwoHundredK", "TwoHundredKToOneM", "OneToFiveM", "OverFiveM"]


def _add_compare(add, add_ci, tag, word, c):
    """The four shapes of one fit (settlement_shape.compare)."""
    pw = "% per tenfold"
    add(tag + "N", c["n"], 0, f"{word}: readings or localities in the fit", "rows")
    add_ci(tag + "LinearSlope", *c["linear"]["slope"], 2, f"{word}: linear model, slope", pw)
    q = c["quadratic"]
    add_ci(tag + "QuadSquare", *q["square"], 2, f"{word}: quadratic model, coefficient of the square", "%")
    add_ci(tag + "QuadSlopeOneK", *q["slope_1k"], 2, f"{word}: quadratic model, slope at 1,000", pw)
    add_ci(tag + "QuadSlopeOneM", *q["slope_1M"], 2, f"{word}: quadratic model, slope at 1 million", pw)
    for mo in ("broken", "step"):
        x, mtg = c[mo], tag + SHAPE_MODEL[mo]
        what = "breakpoint" if mo == "broken" else "threshold"
        add(mtg + "K", 10 ** x["k"], 0, f"{word}: {mo} model, estimated {what}", "inhabitants")
        for key, kw in (("k_lr", "Lr"), ("k_boot", "Boot")):
            for i, end in enumerate(("Lo", "Hi")):
                add(f"{mtg}K{kw}{end}", 10 ** x[key][i], 0, f"{word}: {mo} model, {what}, "
                    f"{'profile-likelihood' if kw == 'Lr' else 'country-bootstrap'} 95 % interval "
                    f"{'lower' if end == 'Lo' else 'upper'} end", "inhabitants")
    b = c["broken"]
    add_ci(tag + "BrokenBelow", *b["below"], 2, f"{word}: broken stick, slope below the breakpoint", pw)
    add_ci(tag + "BrokenAbove", *b["above"], 2, f"{word}: broken stick, slope above the breakpoint", pw)
    add_ci(tag + "BrokenDiff", *b["difference"], 2, f"{word}: broken stick, slope above minus below", pw)
    add_ci(tag + "StepSize", *c["step"]["step"], 2, f"{word}: step model, step at the threshold", "%")
    for mo, mtg in SHAPE_MODEL.items():
        x = c[mo]
        add(f"{tag}{mtg}DeltaAic", x["d_aic"], 1, f"{word}: {mo} model, AIC minus the linear model's", sign=True)
        add(f"{tag}{mtg}CvGain", x["cv_gain"], 3, f"{word}: {mo} model, leave-one-country-out prediction error "
            "below the linear model's", "%", sign=True)
    add(tag + "BestCv", 0, 0, f"{word}: model with the smallest cross-validated error", text=c["best_cv"])
    add(tag + "BestAic", 0, 0, f"{word}: model with the smallest AIC", text=c["best_aic"])


def add_worldpop_traffic_values(add, add_ci, values, wp, tr, log=print):
    """Values of utils/city_size/worldpop_traffic.py (exploratory, defined after both protocols' results); tr None:
    WorldPop only."""
    values.topic = "Small settlements: WorldPop population as settlement size (exploratory, after both protocols)"
    log("WorldPop population within 2, 5 and 10 km of each locality's point as settlement size (exploratory, after "
        "both protocols; primary radius 5 km, fixed before any outcome). Read from stored results: " + wp["source"])
    for r, rw in RADIUS_WORD.items():
        for key, kw, other in (("ucdb", "Ucdb", "GHS-UCDB population (matched localities)"),
                               ("listed", "Listed", "listed population")):
            rr, n, ratio = wp["checks"][f"{key}_{r}"]
            add(f"Wp{rw}KmVs{kw}R", rr, 2, f"Pearson r of log WorldPop within {r} km and log {other}; {n:,} "
                "localities")
            add(f"Wp{rw}KmVs{kw}Ratio", ratio, 2, f"median of WorldPop within {r} km over the {other}")
    pw = "% per tenfold"
    for m, (mt, mw) in SHAPE_MEASURE.items():
        for r, rw in RADIUS_WORD.items():
            x, tag = wp["results"][m][r], f"Wp{rw}Km{mt}"
            word = f"exploratory, WorldPop within {r} km as size, {mw}"
            for k, cw in enumerate(CLASS_WORD):
                n, nl = x["classes"][k]
                add(f"{tag}Class{cw}Localities", nl, 0, f"{word}: localities in class {cw}", "localities")
            v = x["village"]
            add(f"{tag}VillageRows", v["villages"], 0, f"{word}: rows below 5,000", "rows")
            for key, kt in (("pooled", "Pooled"), ("within", "Within")):
                if v[key] is None:
                    add(f"{tag}VillageDrop{kt}", 0, 0, f"{word}: below 5,000 against 1 to 5 million, {key} (needs "
                        "at least 20 localities of 1 to 5 million and 5 below 5,000)", text="not estimable")
                else:
                    add_ci(f"{tag}VillageDrop{kt}", *v[key], 2, f"{word}: below 5,000 against 1 to 5 million, "
                           f"{key}, per pedestrian", "%")
            for (wt, cut), val in x["above"].items():
                add_ci(f"{tag}{SHAPE_WEIGHT[wt][0]}Above{'FiftyK' if cut == 5e4 else 'TwoHundredK'}", *val[:3], 2,
                       f"{word}, {SHAPE_WEIGHT[wt][1]}: linear slope from {cut:,.0f} up, within countries "
                       f"({val[3]:,} rows, {val[4]} countries)", pw)
            if r == 5:
                for wt, (wtg, ww) in SHAPE_WEIGHT.items():
                    _add_compare(add, add_ci, f"{tag}{wtg}", f"{word}, {ww}", x[wt])
            else:
                add_ci(f"{tag}PedLinearSlope", *x["pedestrians"]["linear"]["slope"], 2,
                       f"{word}, per pedestrian: linear model, slope", pw)

    if tr is not None:
        add_traffic_values(add, add_ci, values, tr, log)


def add_traffic_values(add, add_ci, values, tr, log=print):
    """Values of the motor-traffic check of utils/city_size/worldpop_traffic.py."""
    pw = "% per tenfold"
    values.topic = "Small settlements: motor traffic as a covariate (exploratory, after both protocols)"
    log("Motor traffic (exploratory, after both protocols): vehicles (cars, motorcycles, buses, trucks; tracked "
        "boxes, the filming car left out) per minute of footage in each segment, as log(1 + vehicles per minute). "
        "Read from stored results: " + tr["source"])
    for m, (mt, mw) in SHAPE_MEASURE.items():
        x = tr[m]
        add(f"Traffic{mt}RowsMissing", x["rows_without_traffic"], 0, f"{mw}: rows without a traffic value", "rows")
        for wt, (wtg, ww) in SHAPE_WEIGHT.items():
            y, tag, word = x[wt], f"Traffic{mt}{wtg}", f"exploratory, {mw}, {ww}"
            for key, kt in (("pooled", "Pooled"), ("within", "Within")):
                add_ci(f"{tag}VillageDrop{kt}", *y["village"][key], 2, f"{word}: below 5,000 against 1 to 5 million, "
                       f"{key}, without traffic (same rows)", "%")
                add_ci(f"{tag}VillageDropTraffic{kt}", *y["village_cov"][key], 2, f"{word}: below 5,000 against 1 "
                       f"to 5 million, {key}, with log(1 + vehicles per minute)", "%")
                add_ci(f"{tag}TrafficCoef{kt}", *y["village_cov"][key + "_cov"], 2, f"{word}: coefficient of "
                       f"log(1 + vehicles per minute) in the comparison below 5,000, {key}", "% per unit")
            add(f"{tag}BrokenK", 10 ** y["k"], 0, f"{word}: breakpoint of the broken stick (as in the shape "
                "comparison)", "inhabitants")
            for key, kt in (("broken", ""), ("broken_cov", "Traffic")):
                for side in ("below", "above"):
                    add_ci(f"{tag}Broken{kt}{side.title()}", *y[key][side], 2, f"{word}: broken stick, slope "
                           f"{side} the breakpoint, within countries, " + ("with log(1 + vehicles per minute)"
                                                                           if kt else "without traffic"), pw)
    g = tr["gradient"]
    add("TrafficSegments", g["segments"], 0, "segments with valid step-frequency readings and a traffic value",
        "segments")
    add("TrafficZeroShare", 100 * g["zero_share"], 3, "share of these segments without any vehicle", "%")
    for wt, wtg in (("segments", "Seg"), ("localities", "Loc")):
        for fe, ft in (("pooled", "Pooled"), ("within", "Within")):
            v, lo, hi, n = g[(wt, fe)]
            add_ci(f"TrafficGradient{wtg}{ft}", v, lo, hi, 2, f"exploratory: log(1 + vehicles per minute) against "
                   f"log10 settlement size, {wt} ({n:,}), {fe}: % change of 1 + vehicles per minute per tenfold", "%")
        add_ci(f"TrafficGradient{wtg}Village", *g[(wt, "village")], 2, f"exploratory: 1 + vehicles per minute below "
               f"5,000 against 1 to 5 million, {wt}, within countries", "%")
    for k, cw in enumerate(CLASS_WORD):
        if k in g["class_median"]:
            add(f"TrafficMedian{cw}", g["class_median"][k], 1, f"median vehicles per minute of the segments, class "
                f"{cw}", "vehicles per minute")

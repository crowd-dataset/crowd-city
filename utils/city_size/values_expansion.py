"""Values of utils/city_size/expansion.py (walking pace with more localities and footage): the added footage and what
was left out, the placement of the earlier rows, counts by size class, outcomes E1 to E3 on the enlarged sample and on
the added footage alone, and the earlier analyses' designs repeated on the enlarged sample (written as tables to
_output/city_size/expansion/ and logged row by row)."""
import numpy as np

from utils.city_size.values_small_settlements import CLASS1

SAMPLE = {"enlarged": ("Enlarged", "enlarged sample"), "added": ("Added", "added footage alone")}
MEASURE = {"crossing_speed": ("Speed", "crossing speed (production model)"),
           "crossing_speed_absolute_model": ("SpeedAbs", "crossing speed (absolute speed model)"),
           "step_frequency_footpath": ("SfFoot", "step frequency of footpath walkers"),
           "step_frequency_crossers": ("SfCross", "step frequency of crossers"),
           "step_frequency_all_walkers": ("SfAll", "step frequency of all valid walkers (box files)")}
MODEL = {"primary": ("", "least squares, country clusters"), "within_countries": ("Within", "within countries"),
         "mixed": ("Mixed", "mixed model"), "within_channel": ("Channel", "within channels"),
         "localities_equal": ("LocEqual", "localities with at least 50 rows weighted equally")}
OUTCOME = {"E2_all": ("SlopeAll", "slope over all sizes, % per tenfold"),
           "E2_below_50k": ("SlopeBelowFiftyK", "slope below 50,000, % per tenfold")}
SHAPE = {"linear": "Linear", "quadratic": "Quadratic", "broken": "Broken", "step": "Step"}
VARIANT = {"all_new": ("AllNew", "all added footage treated as new"),
           "old_places": ("OldPlaces", "earlier rows in their old localities")}
WEIGHT = {"pedestrians": ("", "per pedestrian"), "localities": ("Loc", "localities with at least 50 rows")}
CLASS_WORDS = {"[0k, 5k)": "below 5,000", "[5k, 20k)": "5,000 to 20,000", "[20k, 50k)": "20,000 to 50,000",
               "[50k, 200k)": "50,000 to 200,000", "[200k, 1M)": "200,000 to 1 million",
               "[5M, inf)": "5 million or more", "[1M, 5M)": "1 to 5 million"}


def add_expansion_values(values, res, log=print, output=None):
    source = res["source"]
    blind = "" if res["blind"] is None else f" [BLIND TEST, seed {res['blind']}: added values shuffled]"

    def add(name, value, nd, desc, unit="", text=None, sign=False):
        values.add("expansion" + name, value, nd, unit, desc + blind, source, sign, text)

    def add_ci(name, v, lo, hi, nd, desc, unit="%"):
        values.add_interval("expansion" + name, v, lo, hi, nd, unit, desc + blind, source, True)

    info = res["info"]
    values.topic = "Expansion: added footage and what was left out"
    add("Segments", info["segments"], 0, "added segments in the finished chunks", "segments")
    add("Hours", info["hours"], 0, "hours of the added segments", "h")
    add("OverlapSegments", info["overlap_segments_left_out"], 0,
        "added segments left out whole because they overlap footage processed earlier", "segments")
    add("OverlapHours", info["overlap_hours_left_out"], 2, "hours of these segments", "h")
    add("OverlapSeconds", info["overlap_seconds_shared"], 0, "seconds these segments share with earlier footage", "s")
    add("NoDetections", info["segments_without_detections"], 0, "added segments without a converted box file",
        "segments")
    add("LongDrives", info["long_drive_segments"], 0,
        "added segments of drives longer than 4.5 h (left out of the video-window measures)", "segments")
    for m, n in res["duplicates"].items():
        code, words = MEASURE[m]
        add(f"Duplicate{code}", n, 0, f"{words}: added rows left out as already in the earlier table", "rows")
    values.topic = "Expansion: earlier rows in the current localities"
    for m, p in res["placement"].items():
        code, words = MEASURE[m]
        add(f"Earlier{code}", p["rows"], 0, f"{words}: earlier rows", "rows")
        add(f"Earlier{code}KeptPlace", p["kept_earlier_place"], 0,
            f"{words}: earlier rows whose footage lies in no current locality (earlier place kept)", "rows")
        add(f"Earlier{code}SChanged", p["S_changed"], 0, f"{words}: earlier rows whose settlement size changed",
            "rows")
        add(f"Earlier{code}CountryChanged", p["country_changed"], 0, f"{words}: earlier rows whose country changed",
            "rows")

    _counts(add, values, res["counts"], "", "")
    _estimates(add, add_ci, values, res["estimates"], "", "", log)
    _shapes(add, add_ci, values, res["shape"], "", "", log)
    for v, (vc, vw) in VARIANT.items():
        if v in res.get("variants", {}):
            x = res["variants"][v]
            _counts(add, values, x["counts"], vc, vw, all_only=True)
            _estimates(add, add_ci, values, x["estimates"], vc, vw, log)
            _shapes(add, add_ci, values, x["shape"], vc, vw, log)
    from utils.city_size.values_small_settlements import add_worldpop_traffic_values
    covs = [("Enlarged", "enlarged sample", (res["repeated"] or {}).get("covariates")),
            ("Added", "added footage alone", res.get("covariates_added"))]
    for code, words, cov in covs:
        if cov is None:
            continue
        for part in ("worldpop", "traffic"):
            if "note" in cov[part]:
                log(f"Expansion, {words}: {part} check not made: {cov[part]['note']}")
        if "note" in cov["worldpop"]:
            continue
        tr = None if "note" in cov["traffic"] else cov["traffic"]
        cov["worldpop"]["source"] = source
        if tr is not None:
            tr["source"] = source

        def add_c(name, *x, code=code, **kw):
            add(code + name, *x, **kw)

        def add_ci_c(name, *x, code=code, **kw):
            add_ci(code + name, *x, **kw)

        add_worldpop_traffic_values(add_c, add_ci_c, _Topic(values, f"Expansion, {words}: "), cov["worldpop"],
                                    tr, log)
    if output is not None and res["repeated"] is not None:
        _repeated(res["repeated"], output, log, blind)


def _counts(add, values, counts, vc, vw, all_only=False):
    values.topic = "Expansion: counts by settlement size" + (f", {vw}" if vw else "")
    for s, C in counts.items():
        sc, sw = SAMPLE[s]
        sc, sw = vc + sc, sw + (f" ({vw})" if vw else "")
        if all_only:
            C = C[C["class"] == "all"]
        for r in C.itertuples():
            mc, mw = MEASURE[r.measure]
            cc = "All" if r._2 == "all" else CLASS1[r._2]
            cw = "all sizes" if r._2 == "all" else CLASS_WORDS[r._2]
            base = f"{sw}, {mw}, {cw}"
            add(f"{sc}{mc}{cc}Rows", r.rows, 0, f"{base}: valid rows", "rows")
            add(f"{sc}{mc}{cc}Localities", r.localities, 0, f"{base}: localities", "localities")
            add(f"{sc}{mc}{cc}RowsFiltered", r.rows_filtered, 0, f"{base}: valid rows in localities with at least 50",
                "rows")
            add(f"{sc}{mc}{cc}LocalitiesFiltered", r.localities_filtered, 0,
                f"{base}: localities with at least 50 valid rows", "localities")
            if r._2 == "all":
                add(f"{sc}{mc}Countries", r.countries, 0, f"{base}: countries", "countries")
                add(f"{sc}{mc}Hours", r.hours, 1, f"{base}: hours of footage", "h")


def _estimates(add, add_ci, values, estimates, vc, vw, log):
    for s, E in estimates.items():
        sc, sw = SAMPLE[s]
        sc, sw = vc + sc, sw + (f" ({vw})" if vw else "")
        values.topic = f"Expansion: differences by size class and slopes, {sw}"
        for r in E[E.note == ""].itertuples():
            mc, mw = MEASURE[r.measure]
            md, mdw = MODEL[r.model]
            if r.outcome == "E1":
                name, words = f"{sc}{mc}{md}{CLASS1[r.term]}", f"{CLASS_WORDS[r.term]} against 1 to 5 million"
            else:
                oc, ow = OUTCOME[r.outcome]
                name, words = f"{sc}{mc}{md}{oc}", ow
            add_ci(name, r.pct, r.pct_lo, r.pct_hi, 2, f"{sw}, {mw}, {mdw}: {words}")
            add(name + "N", r.n, 0, f"{sw}, {mw}, {mdw}: {words}, rows", "rows")
            if r.measure == "crossing_speed" and r.model in ("primary", "within_countries") and \
                    np.isfinite(getattr(r, "pct_div_K", np.nan)):
                add_ci(name + "DivK", r.pct_div_K, r.pct_lo_div_K, r.pct_hi_div_K, 2,
                       f"{sw}, {mw}, {mdw}: {words}, divided by K")
        for r in E[E.note != ""].itertuples():
            log(f"Expansion, {sw}: {r.measure} {r.outcome} {r.model} not estimated: {r.note}")


def _shapes(add, add_ci, values, shape, vc, vw, log):
    for s, S in shape.items():
        sc, sw = SAMPLE[s]
        sc, sw = vc + sc, sw + (f" ({vw})" if vw else "")
        values.topic = f"Expansion: shape of pace against settlement size, {sw}"
        for m, by in S.items():
            mc, mw = MEASURE[m]
            for w, r in by.items():
                wc, ww = WEIGHT[w]
                base = f"{sw}, {mw}, {ww}"
                if "note" in r:
                    log(f"Expansion, {base}: shapes not compared: {r['note']}")
                    continue
                pre = f"{sc}Shape{mc}{wc}"
                add(pre + "BestAic", 0, 0, f"{base}: shape with the lowest AIC", text=r["best_aic"])
                add(pre + "BestCv", 0, 0, f"{base}: shape with the lowest cross-validation error", text=r["best_cv"])
                for model, code in SHAPE.items():
                    add(pre + code + "DeltaAic", r[model]["d_aic"], 1, f"{base}: {model}, AIC minus linear AIC",
                        sign=True)
                add(pre + "Bend", 10 ** r["broken"]["k"], 0, f"{base}: bend of the broken stick (settlement size)",
                    "inhabitants")
                add_ci(pre + "BrokenBelow", *r["broken"]["below"], 2, f"{base}: broken stick, slope below the bend, "
                       "% per tenfold")
                add_ci(pre + "BrokenAbove", *r["broken"]["above"], 2, f"{base}: broken stick, slope above the bend, "
                       "% per tenfold")
                add_ci(pre + "LinearSlope", *r["linear"]["slope"], 2, f"{base}: linear slope, % per tenfold")


class _Topic:
    """values with a prefix on every topic set through it."""

    def __init__(self, values, prefix):
        self.__dict__.update(_v=values, _p=prefix)

    def __setattr__(self, k, v):
        setattr(self._v, k, self._p + v if k == "topic" else v)

    def __getattr__(self, k):
        return getattr(self._v, k)


def _repeated(rep, output, log, blind):
    """The earlier analyses' designs on the enlarged sample: tables and one log line per estimate."""
    folder = output / "expansion"
    folder.mkdir(parents=True, exist_ok=True)
    rep["stage1"].to_csv(folder / "repeated_stage1.csv", index=False)
    rep["stage2"].to_csv(folder / "repeated_stage2.csv", index=False)
    rep["figure"].to_csv(folder / "repeated_size_class_figure.csv", index=False)
    log(f"Expansion, enlarged sample, earlier designs repeated{blind}: tables in {folder}")
    log(f"Expansion, enlarged sample, first-stage design: classes {', '.join(rep['stage1_classes'])}; "
        f"decision: {rep['stage1_verdict']['rule']}")
    for r in rep["stage1"].dropna(subset=["pct"]).itertuples():
        log(f"Expansion, enlarged sample, first-stage design, {r.population}, {r.model}, {r.outcome}, {r.term}: "
            f"{r.pct:+.2f} % [{r.pct_lo:+.2f}, {r.pct_hi:+.2f}] ({r.tracks} readings, {r.localities} localities)")
    log(f"Expansion, enlarged sample, second-stage design: decision {rep['stage2_rule']}")
    for r in rep["stage2"].itertuples():
        log(f"Expansion, enlarged sample, second-stage design, {r.measure}, {r.reference}, {r.outcome}, {r.model}, "
            f"{r.term}: {r.pct:+.2f} % [{r.pct_lo:+.2f}, {r.pct_hi:+.2f}] (n {r.n})")
    for r in rep["figure"].itertuples():
        log(f"Expansion, enlarged sample, size-class figure, {r.series}, {r._2}: {r.pct:+.2f} % (n {r.n})")
    sh = rep["shape"]
    for m in ("step_frequency", "crossing_speed"):
        for w in ("pedestrians", "localities"):
            c = sh[m][w]
            log(f"Expansion, enlarged sample, shape design, {m}, {w}: best AIC {c['best_aic']}, "
                f"best CV {c['best_cv']}, bend {10 ** c['broken']['k']:,.0f}, "
                f"below {c['broken']['below'][0]:+.2f} %, above "
                f"{c['broken']['above'][0]:+.2f} % per tenfold")
    ex = rep["exploratory"]
    for k in ("pooled", "covariates", "covariates_within", "within_channel"):
        for g, (e, lo, hi) in ex[k].items():
            log(f"Expansion, enlarged sample, exploratory contrast {k}, {g} against cities: {e:+.2f} % "
                f"[{lo:+.2f}, {hi:+.2f}]")

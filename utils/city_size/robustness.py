"""Second part of the results: sample facts, selection funnel, populations, GHSL match, classes, between-country
and log-difference rows, controls, income, field studies, and the sample by region and income group.

Definitions:
- % per tenfold = 100 b / mean of the measure's locality means at >= 50 tracks (one denominator for all robustness
  rows of a measure); speed in real units = / AD (pooled calibration), AD log-normal draws carried.
- Income group: World Bank thresholds for FY2025 (GNI per head, Atlas, 2023 US$: low <= 1,145; lower-middle
  1,146-4,515; upper-middle 4,516-14,005; high > 14,005) applied to the country's GDP per head in current US$
  (NY.GDP.PCAP.CD, latest year <= 2023). A stand-in: GDP, not GNI. The tables use the official classification; the
  stand-in is kept as a comparison.
- Companion with box height and duration held: Frisch-Waugh within video (y and the companion indicator residualised
  on video-demeaned median box height and duration), SE clustered by video as within_video().
- Daytime, walking alone (exploratory, added later): the main row on tracks filmed in daylight (time of day of
  the segment in the mapping) by pedestrians with nobody near them (loose companion rule, the "alone" of the
  companion contrast; step frequency of crossers also with joined identities, as there), localities with >= 50 such
  tracks. Footpath walkers have no companion classification, so that measure has no such row.
- Within channel (exploratory, added later): locality-by-channel means of the localities of the main row on
  log10 GHSL population with channel fixed effects (and with channel and country fixed effects), channels that filmed
  at least two of those localities; also at crossing level. SE clustered by country.
- National stature (exploratory, added after the main results): the pooled GHSL row on the localities whose country
  has a mean adult height (reference_data/height_data.csv, 2019, mean of men and women), without and with the centred
  height as a covariate; height coefficient per 10 cm in % of the measure's mean.
- Equivalence (TOST): the 90 % interval of the share of the classic relation of each main row against +-50 %.
"""
import re

import numpy as np
import pandas as pd
from scipy import integrate, stats

from utils.city_size.measures import MEASURES
from utils.city_size.regression import ols_cluster, within_video
from utils.city_size.sources import ROOT, save_json


def robustness_results(src, data, cal, R, lidar, check):
    CLASSIC_MAX_POP = 3e6     # upper population of the classic study's places
    ND = cal["draws"]
    # between localities/videos (robustness rows, classes, crowding) the common-shift constant; within a video
    # (companion) the average derivative. Same seed as ADD, so the draws share their standard normals.
    KB = data.constants["between"][0]
    KBD = data.draws("between", 20261219)
    WS, WSD = data.constants["within"][0], data.draws("within", 20261219)   # within-segment constant (dashcam)
    CONV = {"between": (KB, KBD), "within": (WS, WSD)}
    LIT = R["literature"]
    EPS_L = LIT["eps_lit"]
    RNG = np.random.default_rng(20261220)
    res = {}

    def conv(b, se, mean, speed, kind="between", rng=None):
        """% of mean per unit x, with CI; speed in real units (/constant of the kind, its draws). rng: a generator of
        its own (rows added later, so that the draws of the earlier rows stay as they were)."""
        if speed:
            a_, dd_ = CONV[kind]
            d = 100 * (rng or RNG).normal(b, se, ND) / dd_ / mean
            return {"pct": 100 * b / a_ / mean, "pct_lo": float(np.quantile(d, .025)),
                    "pct_hi": float(np.quantile(d, .975)), "constant": kind}
        return {"pct": 100 * b / mean, "pct_lo": 100 * (b - 1.96 * se) / mean, "pct_hi": 100 * (b + 1.96 * se) / mean}

    def conv_ci(b, lo, hi, mean, speed):
        """Rows with a bootstrap CI and no SE (instrument rows): CI ends converted with the constant at its
        point value."""
        k = 100 / mean / (KB if speed else 1)
        return {"pct": b * k, "pct_lo": lo * k, "pct_hi": hi * k}

    MEAS = list(MEASURES)
    SPEED = {M: M == "P_speed" for M in MEAS}
    STORED = {"P_speed": "city_size/rows_P_speed.csv", "sf_v2_crossers": "city_size/rows_sf_v2_crossers.csv",
              "sf_v2_footpath": "city_size/rows_sf_v2_footpath.csv"}
    SJSON = {"P_speed": "city_size/results_P_speed.json", "sf_v2_crossers": "city_size/results_sf_v2_crossers.json",
             "sf_v2_footpath": "city_size/results_sf_v2_footpath.json"}

    # ============================================================================== data set facts
    MT = src.csv("crossings/speed_by_locality.csv")
    first = src.json("step_frequency/first_pass_summary.json")
    v2s = src.json("step_frequency/tables_summary.json")
    SS2 = src.csv("step_frequency/segment_stats_v2.csv.gz")
    nall = SS2.groupby("measure").n_all.sum()
    mp = src.csv("localities/mapping.csv.gz")
    ids983 = [int(k) for k in src.json("footage/analysed_localities.json")["places"]]

    def _pl(s):
        return [x for x in str(s).strip("[]").split(",") if x != ""]

    def _pll(s):
        return [[int(float(y)) for y in g.split(",") if y.strip() != ""] for g in re.findall(r"\[([^\]]*)\]",
                                                                                             str(s)[1:-1])]

    seg = []
    for r in mp[mp.id.isin(ids983)].itertuples():
        for i, vid in enumerate(_pl(r.videos)):
            st, en = _pll(r.start_time)[i], _pll(r.end_time)[i]
            for a, b in zip(st, en):
                seg.append((r.id, vid, a, b))
    SEG = pd.DataFrame(seg, columns=["id", "video", "start", "end"]).assign(key=lambda d: d.video + "_" +
                                                                            d.start.astype(str))
    SEG = SEG.drop_duplicates("key")
    stems1 = src.csv("step_frequency/segment_stats_v1.csv.gz", usecols=["stem"]).stem.drop_duplicates()
    k1 = stems1.str.rsplit("_", n=2)
    keys1 = k1.str[0] + "_" + k1.str[1]
    check("person-track segments found in the mapping", float(keys1.isin(SEG.key).mean()), 1.0, 0,
          "results/full_run/localities/mapping.csv.gz")
    segP = SEG[SEG.key.isin(set(keys1))]
    P_ALL = src.csv("crossings/reliable_crossings.csv.gz", dtype={"video": str, "track": str})
    picks = src.csv("crossings/picks.csv.gz", usecols=["valid"])
    check("picks (road rule)", len(picks), MT.detected_crossing_tracks.sum(), 0,
          "results/full_run/crossings/speed_by_locality.csv")
    # the by-city table counts at the name's rate; plus gained and minus lost in the replay at the exact rate
    _rt = src.csv("crossings/exact_rate_replay.csv.gz", usecols=["segment", "track", "kind", "status"],
                  dtype=str)
    _net = int((_rt[_rt.kind == "exact"].status == "valid").sum()) - int((_rt[_rt.kind == "name"].status ==
                                                                          "valid").sum())
    check("reliable speeds (by-city table + net change of the replay)", int(picks.valid.sum()),
          int(MT.reliable_metric_speed_tracks.sum()) + _net, 0, "results/full_run/crossings/speed_by_locality.csv; "
          "results/full_run/crossings/exact_rate_replay.csv.gz")
    check("P table rows = reliable", len(P_ALL), int(picks.valid.sum()), 0,
          src.label("crossings/reliable_crossings.csv.gz"))
    facts = {"localities": int(len(MT)), "countries": int(MT.country.nunique()), "localities_indexed": 1000,
             "segments_with_detections": int(MT.source_videos.sum()),
             "videos_unique_mapping": int(SEG[SEG.id.isin(ids983)].video.nunique()),
             "person_tracks_tracker": int(MT.person_tracks.sum()), "sf_files": first["files_done"],
             "sf_person_tracks": first["tracks"], "sf_crossers": first["crossers"],
             "sf_footpath_ge3s": first["walkers_ge3s"], "sf_population_riders_out": v2s["v2"]["tracks_in_population"],
             "segments_with_person_tracks": int(len(segP)), "videos_with_person_tracks": int(segP.video.nunique()),
             "hours_with_person_tracks": float((segP.end - segP.start).sum() / 3600),
             "segments_listed_983": int(len(SEG)), "hours_listed_983": float((SEG.end - SEG.start).sum() / 3600),
             "P_videos_after_limit": None}
    res["data"] = facts

    # footage actually processed = the detection files (one per segment), listed with their frame range by
    # segment_frames.py
    # (parquet statistics, no data read).
    # Hours = mapping duration (end - start) of each processed segment of the 983 localities; the detected frame span
    # ((last - first frame + 1) / fps) is kept as a check (lower bound: frames without any detection at the ends).
    SF_ = src.csv("footage/segment_frames.csv.gz")
    _k = SF_.stem.str.rsplit("_", n=2)
    SF_["key"] = _k.str[0] + "_" + _k.str[1]
    SF_["span_s"] = (SF_.f_max - SF_.f_min + 1) / SF_.fps
    SP_ = SF_.merge(SEG[["key", "id", "start", "end"]], on="key", how="inner")
    SP_["dur_s"] = SP_.end - SP_.start
    check("processed segments: one mapping segment each", int(SP_.key.duplicated().sum()), 0, 0,
          "results/full_run/footage/segment_frames.csv.gz")
    hl = SP_.groupby("id").dur_s.sum() / 3600
    facts.update({"processed_files": int(len(SF_)), "processed_segments_983": int(len(SP_)),
                  "processed_files_outside_983": int(len(SF_) - len(SP_)),
                  "processed_files_empty": int((SP_.rows == 0).sum()),
                  "hours_processed": float(SP_.dur_s.sum() / 3600),
                  "hours_processed_detected_span": float(SP_.span_s.sum() / 3600),
                  "span_over_duration_median": float((SP_.span_s / SP_.dur_s).median()),
                  "processed_localities": int(SP_.id.nunique()),
                  "processed_videos": int(SP_.key.str.rsplit("_", n=1).str[0].nunique()),
                  "hours_per_locality_median": float(hl.median()), "hours_per_locality_min": float(hl.min()),
                  "hours_per_locality_max": float(hl.max()), "hours_per_locality_mean": float(hl.mean())})
    hl.rename("hours").to_csv(src.output / "data" / "hours_per_locality.csv")
    # hours against the cap. The draw of footage of the full run reproduced with the project's code and the run's
    # settings (tools/full_run/crossings/selection_draw.py): each locality's segments in a seeded random
    # order, segments without a detection file skipped, the last drawn segment cut to the remaining budget (the worker
    # trims its frames). The file hours above count whole files, also files that were never drawn.
    DRW = src.csv("footage/selection_draw.csv.gz")
    DJ = src.json("footage/selection_draw.json")
    CAP = DJ["config"]["max_footage_hours_per_city"]
    check("drawn segments all have a processed file", int((~DRW.key.isin(SP_.key)).sum()), 0, 0,
          "results/full_run/footage/selection_draw.csv.gz")
    undrawn = SP_[~SP_.key.isin(DRW.key)]
    _cf = src.csv("crossings/crossings_on_road.csv.gz", usecols=["segment"],
                  dtype=str).segment.drop_duplicates()
    _ck = set(_cf.str.rsplit("_", n=1).str[0])
    check("crossing segments outside the reproduced draw", len(_ck - set(DRW.key)), 0, 0,
          "results/full_run/crossings/crossings_on_road.csv.gz")
    check("undrawn files with a crossing", len(_ck & set(undrawn.key)), 0, 0,
          "results/full_run/crossings/crossings_on_road.csv.gz")
    hd = DRW.groupby("id").dur_drawn_s.sum() / 3600
    over = hl[hl > CAP]
    cut = DRW.dur_full_s - DRW.dur_drawn_s
    check("file hours = drawn full + undrawn (per locality)",
          float((hl - (DRW.groupby("id").dur_full_s.sum() / 3600).reindex(hl.index).fillna(0) -
                 (undrawn.groupby("id").dur_s.sum() / 3600).reindex(hl.index).fillna(0)).abs().max()), 0, 1e-9,
          "results/full_run/footage/selection_draw.csv.gz")
    facts.update({"cap_hours": CAP, "hours_analysed": float(hd.sum()),
                  "hours_per_locality_max_analysed": float(hd.max()),
                  "hours_per_locality_median_analysed": float(hd.median()),
                  "hours_per_locality_mean_analysed": float(hd.mean()), "localities_drawn": int(hd.size),
                  "localities_at_cap": int((hd > CAP - 1e-6).sum()), "localities_file_hours_over_cap": int(len(over)),
                  "file_hours_over_cap_max_excess": float(over.max() - CAP),
                  "file_hours_over_cap_median_excess": float((over - CAP).median()), "segments_drawn": int(len(DRW)),
                  "files_undrawn": int(len(undrawn)), "files_undrawn_localities": int(undrawn.id.nunique()),
                  "hours_undrawn": float(undrawn.dur_s.sum() / 3600), "segments_cut": int((cut > 1e-6).sum()),
                  "hours_cut": float(cut.sum() / 3600)})
    assert set(over.index) <= set(hd[hd > CAP - 1e-6].index)

    # ============================================================================== per measure: funnel, populations,
    # match
    X = {M: data.load(M) for M in MEAS}
    L50 = {M: data.loc_table(X[M], 50) for M in MEAS}
    ALL = {M: data.loc_table(X[M], 1) for M in MEAS}
    facts["P_videos_after_limit"] = int(X["P_speed"].video.nunique())
    T2 = src.csv("step_frequency/tracks_v2.csv.gz", usecols=["loc", "crosser"])
    fun = {}
    fun["P_speed"] = [("road-rule crossing picks", int(len(picks))),
                      ("analysed (speed attempted)", int(MT.analysed_crossing_tracks.sum())),
                      ("reliable speed", int(picks.valid.sum())),
                      ("after the drive limit", int(len(X["P_speed"]))),
                      ("in localities with >= 50", int(L50["P_speed"].n.sum()))]
    for M, cr, tracked, pop, valid in (("sf_v2_crossers", True, first["crossers"], int(nall["crossers"]),
                                        v2s["v2"]["valid_crossers"]), ("sf_v2_footpath", False, first["walkers_ge3s"],
                                                                       int(nall["other"]),
                                                                       v2s["v2"]["valid_footpath"])):
        fun[M] = [("person tracks of the measure" + ("" if cr else " (>= 3 s)"), tracked), ("riders left out", pop),
                  ("valid step frequency (v2)", valid),
                  ("with a locality", int((T2.crosser.astype(bool) == cr).where(T2["loc"].notna(), False).sum())),
                  ("after the drive limit", int(len(X[M]))), ("in localities with >= 50", int(L50[M].n.sum()))]
    for M in MEAS:
        check(f"{M} tracks after drive limit", fun[M][-2][1], R[M]["tracks_after_drive_limit"], 0, "main results")
        check(f"{M} tracks in >= 50", fun[M][-1][1], R[M]["tracks_in_50"], 0, "main results")
    res["funnel"] = {M: [{"step": s, "n": n, "share_out": (None if i == 0 else 1 - n / fun[M][i - 1][1])}
                         for i, (s, n) in enumerate(fun[M])] for M in MEAS}

    G = src.csv("localities/ghsl_match.csv.gz").set_index("id")
    pops, match = {}, {}
    for M in MEAS:
        L = L50[M]
        p = {}
        for dfn, col in (("ghsl", "ucdb_pop"), ("mapping", "population_locality")):
            v = L[col].where(L[col] > 0).dropna()
            p[dfn] = {"n": int(len(v)), "min": float(v.min()), "median": float(v.median()), "max": float(v.max())}
        pops[M] = p
        g = G.reindex(L.index)
        cen = L.assign(centre=g.ucdb_id).dropna(subset=["centre"])
        match[M] = {"n": int(len(L)), **{k: int((g.match == k).sum()) for k in ("contains", "nearest_within_10km",
                                                                                "unmatched")},
                    "centres": int(cen.centre.nunique()),
                    "centres_multi_country": int((cen.groupby("centre").iso3.nunique() > 1).sum()),
                    "suburbs": int(L.suburb.astype(bool).sum()),
                    "shared_centres": int(g.ucdb_id.dropna().duplicated(keep=False).sum()),
                    "median_distance_nearest_km": float(g.distance_km[g.match == "nearest_within_10km"].median())}
        check(f"{M} GHSL matched localities", match[M]["contains"] + match[M]["nearest_within_10km"],
              R[M]["localities_ghsl"], 0, "main results")
    g983 = G.reindex(ids983)
    match["all_983"] = {"n": 983, **{k: int((g983.match == k).sum()) for k in ("contains", "nearest_within_10km",
                                                                               "unmatched")},
                        "median_distance_nearest_km": float(g983.distance_km[g983.match ==
                                                                             "nearest_within_10km"].median())}
    p983 = data.info.reindex(ids983)
    pops["all_983"] = {dfn: {"n": int(v.notna().sum()), "min": float(v.min()), "median": float(v.median()),
                             "max": float(v.max())} for dfn, v in (("ghsl", p983.ucdb_pop.where(p983.ucdb_pop > 0)),
                                                                   ("mapping",
                                                                    p983.population_locality.where(
                                                                        p983.population_locality > 0)))}
    res["populations"], res["ghsl_match"] = pops, match

    # ============================================================================== classes (from main results) in %
    # of mean
    cls = {}
    for M in MEAS:
        S1 = L50[M].dropna(subset=["lpop_ghsl"])
        g = S1["mean"].mean()
        k = 100 / g / (KB if SPEED[M] else 1)
        cls[M] = [{**c, "pct": (c["mean"] - g) * k, "pct_lo": (c["lo"] - g) * k, "pct_hi": (c["hi"] - g) * k}
                  for c in R[M]["classes"]]
    res["classes"] = cls

    # ============================================================================== shares of the classic relation
    EPS_W_DRAWS = lidar["elasticity_draws"]
    EPS_W = R["lidar_elasticity"]["eps_reverse"]
    CLASSIC_PCT = R["classic_pct_per_tenfold_at_mean"]     # classic slope, % of our mean speed per tenfold
    RNG_SH = np.random.default_rng(20261226)

    def add_shares(r_, key, M, mean, sp, rng=None):
        """Share (in %) of the classic relation of a robustness row = its % per tenfold in speed terms / classic % per
        tenfold.
        Speed: real % (common-shift constant, draws carried). Step frequency: % x elasticity (literature, fixed; lidar,
        bootstrap draws). The main row (thr50) takes the shares of the city-size table, so one row has one value. The
        quadratic row (per tenfold squared) has no share."""
        if key == "quadratic":
            return
        if key == "thr50":
            m = R[M]["rows"]["pooled_ghsl"]
            for tag, src in ((("speed", "share"),) if sp else (("lit", "share_lit"), ("lidar", "share_lidar"))):
                for q in ("", "_lo", "_hi"):
                    r_[f"share_{tag}{q}"] = 100 * m[src + q]       # main results shares are fractions
            return
        if "se" in r_ and r_.get("se") is not None:
            bd = (rng or RNG_SH).normal(r_["slope"], r_["se"], ND)
            if sp:
                sh = 100 * (100 * bd / KBD / mean) / CLASSIC_PCT
                r_["share_speed"] = 100 * (100 * r_["slope"] / KB / mean) / CLASSIC_PCT
                r_["share_speed_lo"], r_["share_speed_hi"] = (float(np.quantile(sh, q)) for q in (.025, .975))
            else:
                for tag, eps, ed in (("lit", EPS_L, EPS_L), ("lidar", EPS_W, EPS_W_DRAWS)):
                    sh = 100 * (100 * bd / mean * ed) / CLASSIC_PCT
                    r_[f"share_{tag}"] = 100 * (100 * r_["slope"] / mean * eps) / CLASSIC_PCT
                    r_[f"share_{tag}_lo"], r_[f"share_{tag}_hi"] = (float(np.quantile(sh, q)) for q in (.025, .975))
        else:      # instrument rows: bootstrap CI ends, constants at their point values
            tags = (("speed", 1.0),) if sp else (("lit", EPS_L), ("lidar", EPS_W))
            for tag, eps in tags:
                for q, v in (("", r_["pct"]), ("_lo", r_["pct_lo"]), ("_hi", r_["pct_hi"])):
                    r_[f"share_{tag}{q}"] = 100 * v * eps / CLASSIC_PCT
            r_["share_ci_constants_fixed"] = True

    # ============================================================================== robustness rows,
    # between-country,
    # log difference
    K = src.csv("crossings/companions.csv.gz", dtype={"track": str, "segment": str})
    # time of day of each segment (0 day, 1 night) from the mapping; a segment is named video_start_rate
    night = {}
    for r in mp.itertuples():
        tods, starts = _pll(r.time_of_day), _pll(r.start_time)
        for i, vid in enumerate(_pl(r.videos)):
            for a, t_ in zip(starts[i] if i < len(starts) else [], tods[i] if i < len(tods) else []):
                night[f"{vid}_{a}"] = t_
    # columns of the stored tables these rows read: none gives the weather or the state of the road
    cols = (list(mp.columns) + list(P_ALL.columns) + list(K.columns) +
            list(src.csv("step_frequency/tracks_v2.csv.gz", nrows=1).columns))
    res["weather_columns"] = sorted(c for c in cols if re.search(r"weather|rain|wet|dry|snow|surface", c, re.I))
    RNG_REV = np.random.default_rng(20261228)       # draws of the rows added after the main results
    RNG_ST = np.random.default_rng(20261229)        # draws of the stature rows
    # country mean height of adults, 2019 (mean of men and women), by ISO3 code
    HLAB = "reference_data/height_data.csv"
    _h = pd.read_csv(ROOT / HLAB)
    HEIGHT = ((_h.meanHeightMale + _h.meanHeightFemale) / 2).set_axis(_h.cca3)
    # 2 m air temperature of each locality (NASA POWER climatology 2001-2025, monthly and annual means, degrees C;
    # tools/full_run/population_income/locality_temperature.py) and the upload month of each video
    TLAB = "reference_data/locality_temperature.csv"
    TEMP = pd.read_csv(ROOT / TLAB).set_index("id")
    RNG_T = np.random.default_rng(20261230)         # draws of the temperature rows
    RNG_TA = np.random.default_rng(20261231)        # draws of the rows with temperature as a covariate
    TMONTH = TEMP[[f"t_{i:02d}" for i in range(1, 13)]].set_axis(range(1, 13), axis=1).stack()   # (id, month)
    UPLOAD_MONTH = {}
    for r in mp.itertuples():
        for vid, up in zip(_pl(r.videos), _pl(r.upload_date)):
            if len(up) in (7, 8) and up.isdigit() and 1 <= int(up[-6:-4]) <= 12:
                UPLOAD_MONTH.setdefault(vid, int(up[-6:-4]))

    def fe_slope(d, y, x, fes):
        """Slope of y on x with fixed effects for each column of fes (Frisch-Waugh), SE clustered by country with
        the small-sample factor of ols_cluster (parameters: x, the constant and the fixed effects)."""
        yv, xv = d[y].to_numpy(float), d[x].to_numpy(float)
        if len(fes) == 1:
            g_ = d[fes[0]]
            yr = yv - d.groupby(fes[0])[y].transform("mean").to_numpy()
            xr = xv - d.groupby(fes[0])[x].transform("mean").to_numpy()
            p_ = int(g_.nunique()) + 1
        else:
            Dm = np.column_stack([pd.get_dummies(d[f], dtype=float).to_numpy() for f in fes])
            res_ = np.column_stack([yv, xv]) - Dm @ np.linalg.lstsq(Dm, np.column_stack([yv, xv]), rcond=None)[0]
            yr, xr = res_[:, 0], res_[:, 1]
            p_ = int(np.linalg.matrix_rank(Dm)) + 1
        b = (xr * yr).sum() / (xr ** 2).sum()
        e = yr - b * xr
        gs = pd.factorize(d.iso3)[0]
        Gn, n_ = gs.max() + 1, len(d)
        sc = np.bincount(gs, xr * e)
        se = np.sqrt((sc ** 2).sum() / (xr ** 2).sum() ** 2 * Gn / (Gn - 1) * (n_ - 1) / (n_ - p_))
        return float(b), float(se)

    rob = {}
    for M in MEAS:
        sp = SPEED[M]
        model = data.model(real=sp)
        L = L50[M]
        S1 = L.dropna(subset=["lpop_ghsl"])
        mean = float(L["mean"].mean())
        st = src.csv(STORED[M])
        sj = src.json(SJSON[M])
        rows = {}
        rows["thr30"] = R[M]["extra"]["thr30"]
        rows["thr50"] = R[M]["rows"]["pooled_ghsl"]
        rows["thr100"] = R[M]["extra"]["thr100"]
        mx = R[M]["extra"]["mixed"]
        rows["mixed"] = {"slope": mx["slope"], "se": mx["se"], "n_localities": R[M]["localities_ghsl"],
                         "n_countries": R[M]["countries_ghsl"]}
        rows["density"] = R[M]["extra"]["density"]
        rows["no_suburbs"] = R[M]["extra"]["no_suburbs"]
        ac = sj["all_covariates"]
        rows["composition"] = {"slope": ac["slope"], "se": ac["se"], "n_localities": ac["n_localities"],
                               "n_countries": ac["n_countries"], "exploratory": True}
        for xx, base, key in (("lpop_ghsl", S1, "between_ghsl"), ("lpop_map", L, "between_map")):
            cm = base.dropna(subset=[xx]).groupby("iso3").agg(mean=("mean", "mean"), x=(xx, "mean")).reset_index()
            cm[xx] = cm.x
            r_ = model.row(key, cm, xx)
            lab = f"A2 between countries, country means, {xx} ({'R1 sample' if base is S1 else 'own'}) (after plan)"
            s = st[st.row == lab].iloc[0]
            check(f"{M} {key} slope", r_["slope"], float(s.slope), 5e-6, src.label(STORED[M]))
            rows[key] = r_
        both = L.dropna(subset=["lpop_ghsl", "lpop_map"])
        dd = both.assign(ldiff=both.lpop_ghsl - both.lpop_map)
        r_ = model.row("ldiff", dd, "ldiff")
        s = st[st.row == "A3 log10 GHSL - log10 mapping (after plan)"].iloc[0]
        check(f"{M} log-difference slope", r_["slope"], float(s.slope), 5e-6, src.label(STORED[M]))
        rows["log_difference"] = r_
        # population range of the classic study (cut-off one constant) and 1 million; curvature
        for cut, tag in ((CLASSIC_MAX_POP, "below_classic"), (1e6, "below1m")):
            Sx = S1[S1.ucdb_pop < cut]
            rows[f"{tag}_pooled"] = model.row(f"{tag} pooled", Sx, "lpop_ghsl")
            rows[f"{tag}_within"] = model.row(f"{tag} within", Sx, "lpop_ghsl", fe=True)
        xc = S1.lpop_ghsl - S1.lpop_ghsl.mean()
        bq, seq, _ = ols_cluster(S1["mean"].to_numpy(), np.column_stack([xc, xc ** 2]), S1.iso3)
        rows["quadratic"] = {"slope": float(bq[2]), "se": float(seq[2]), "linear": float(bq[1]),
                             "linear_se": float(seq[1]), "n_localities": int(len(S1)),
                             "n_countries": int(S1.iso3.nunique()), "x_centre": float(S1.lpop_ghsl.mean())}
        if M == "P_speed":
            qs = sj["quadratic"]
            check(f"{M} quadratic term", float(bq[2]), qs["quad"], 1e-8, src.label(SJSON[M]))
        for key, lab in (("iv_ghsl_by_map", "IV: lpop_ghsl instrumented by lpop_map"),
                         ("iv_map_by_ghsl", "IV: lpop_map instrumented by lpop_ghsl")):
            s = st[st.row == lab].iloc[0]
            rows[key] = {"slope": float(s.slope), "lo": float(s.lo), "hi": float(s.hi),
                         "n_localities": int(s.n_localities), "n_countries": int(s.n_countries),
                         "first_stage_F_iid": float(s.first_stage_F_iid), "sensitivity_only": True,
                         "source": src.label(STORED[M])}
        for key, r_ in rows.items():
            r_ = dict(r_)
            if key == "thr50" and sp:      # the main row: its interval as in the city-size table, one value per row
                m_ = R[M]["rows"]["pooled_ghsl"]
                r_.update({"pct": m_["real_pct"], "pct_lo": m_["real_pct_lo"], "pct_hi": m_["real_pct_hi"],
                           "constant": "between"})
            elif "se" in r_ and r_.get("se") is not None:
                r_.update(conv(r_["slope"], r_["se"], mean, sp))
            else:
                r_.update(conv_ci(r_["slope"], r_["lo"], r_["hi"], mean, sp))
            r_ = {k: v for k, v in r_.items() if not isinstance(v, (dict, list))}
            add_shares(r_, key, M, mean, sp)
            rows[key] = r_
        # ---------------------------------------------------------------- rows added later (exploratory)
        new = {}
        mr = data.model(real=sp)        # a model of its own, so that the draws of the rows above stay as they were
        Xn = X[M].assign(night=X[M].segment.str.rsplit("_", n=1).str[0].map(night))
        check(f"{M} tracks with a time of day in the mapping", int(Xn.night.isna().sum()), 0, 0,
              src.label("localities/mapping.csv.gz"))
        if M != "sf_v2_footpath":
            Xd = Xn.merge(K, on=["segment", "track"], how="left")
            Xd = Xd[(Xd.frames > 0) & (Xd.night == 0) & (Xd.any_near_loose == 0)]
            if not sp:
                Xd = Xd[Xd.ids == "joined"]
            Ld = data.loc_table(Xd, 50).dropna(subset=["lpop_ghsl"])
            check(f"{M} daytime-alone localities are localities of the main row",
                  int((~Ld.index.isin(S1.index)).sum()), 0, 0, src.label("crossings/companions.csv.gz"))
            for fe, tag in ((False, "pooled"), (True, "within")):
                r_ = mr.row(f"daytime, alone, {tag}", Ld, "lpop_ghsl", fe=fe)
                new[f"day_alone_{tag}"] = {**r_, "n_tracks": int(Ld.n.sum()), "exploratory": True,
                                           "night_share_all_tracks": float(Xn.night.mean())}
        TRK = src.label("crossings/reliable_crossings.csv.gz" if sp else "step_frequency/tracks_v2.csv.gz")
        Tm = X[M][X[M]["loc"].isin(S1.index)]
        nl = Tm.groupby("channel")["loc"].nunique()
        Tc = Tm[Tm.channel.isin(nl[nl >= 2].index)].join(data.info[["lpop_ghsl"]], on="loc")
        C = Tc.groupby(["channel", "loc"]).agg(mean=("y", "mean"), n=("y", "size"), lpop_ghsl=("lpop_ghsl", "first"),
                                               iso3=("iso3", "first")).reset_index()
        check(f"{M} within-channel cells: tracks", int(C.n.sum()), len(Tc), 0, TRK)
        b_, se_, _ = ols_cluster(C["mean"].to_numpy(), np.column_stack(
            [C.lpop_ghsl, pd.get_dummies(C.channel, drop_first=True, dtype=float)]), C.iso3)
        info_ch = {"n_localities": int(C["loc"].nunique()), "n_cells": int(len(C)),
                   "n_channels": int(C.channel.nunique()), "n_tracks": int(len(Tc)),
                   "n_countries": int(C.iso3.nunique()),
                   "channels_in_two_plus_countries": int((C.groupby("channel").iso3.nunique() > 1).sum()),
                   "exploratory": True}
        for key, d_, yv, fes in (("channel_pooled", C, "mean", ["channel"]),
                                 ("channel_within", C, "mean", ["channel", "iso3"]),
                                 ("channel_crossings", Tc, "y", ["channel"])):
            b, se = fe_slope(d_, yv, "lpop_ghsl", fes)
            new[key] = {"slope": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, **info_ch}
            if key == "channel_pooled":
                check(f"{M} within channel: slope = OLS with channel dummies", b, float(b_[1]), 1e-10, TRK)
                check(f"{M} within channel: SE = OLS with channel dummies", se, float(se_[1]), 1e-10, TRK)
        for key, r_ in new.items():
            r_ = {k: v for k, v in r_.items() if not isinstance(v, (dict, list))}
            r_.update(conv(r_["slope"], r_["se"], mean, sp, rng=RNG_REV))
            add_shares(r_, key, M, mean, sp, rng=RNG_REV)
            rows[key] = r_
        # national stature (exploratory, added after the main results): the pooled GHSL row on the localities whose
        # country has a mean height, without and with the centred height as a covariate
        Sh = S1.assign(height=S1.iso3.map(HEIGHT)).dropna(subset=["height"])
        Sh = Sh.assign(height_c=Sh.height - Sh.height.mean())
        yh = Sh["mean"].to_numpy()
        b0, se0, _ = ols_cluster(yh, Sh[["lpop_ghsl"]].to_numpy(float), Sh.iso3)
        b1, se1, _ = ols_cluster(yh, Sh[["lpop_ghsl", "height_c"]].to_numpy(float), Sh.iso3)
        r0 = mr.row("stature sample", Sh, "lpop_ghsl")
        check(f"{M} stature sample: slope = model row", float(b0[1]), r0["slope"], 1e-12, HLAB)
        hinfo = {"n_localities": int(len(Sh)), "n_countries": int(Sh.iso3.nunique()),
                 "localities_without_height": int(len(S1) - len(Sh)),
                 "countries_without_height": sorted(S1.iso3[~S1.iso3.isin(HEIGHT.index)].unique().tolist()),
                 "exploratory": True}
        hc = conv(10 * b1[2], 10 * se1[2], mean, sp, rng=RNG_ST)
        res.setdefault("stature", {})[M] = {
            **{k: v for k, v in hinfo.items()}, "height_per_10cm_pct": hc["pct"], "height_per_10cm_pct_lo":
            hc["pct_lo"], "height_per_10cm_pct_hi": hc["pct_hi"], "height_coef": float(b1[2]),
            "height_se": float(se1[2]), "height_mean_cm": float(Sh.height.mean()),
            "corr_height_lpop": float(np.corrcoef(Sh.height, Sh.lpop_ghsl)[0, 1]),
            "spearman_height_lpop": float(stats.spearmanr(Sh.height, Sh.lpop_ghsl)[0])}
        for key, b_, se_ in (("stature_without", b0[1], se0[1]), ("stature_with", b1[1], se1[1])):
            r_ = {"slope": float(b_), "se": float(se_), "lo": float(b_ - 1.96 * se_), "hi": float(b_ + 1.96 * se_),
                  **{k: v for k, v in hinfo.items() if not isinstance(v, list)}}
            r_.update(conv(r_["slope"], r_["se"], mean, sp, rng=RNG_ST))
            add_shares(r_, key, M, mean, sp, rng=RNG_ST)
            rows[key] = r_
        # temperature as a positive control (exploratory, added after the main results; protocol written before the
        # association was computed): locality mean on the annual mean 2 m air temperature, and on the normal
        # temperature of the upload month (a proxy for the filming month, mean over the locality's tracks)
        St = S1.join(TEMP[["t_ann"]], how="inner")
        check(f"{M} main-row localities with a temperature", len(St), len(S1), 0, TLAB)
        mo = X[M].video.map(UPLOAD_MONTH)
        tm = pd.Series(TMONTH.reindex(pd.MultiIndex.from_arrays([X[M]["loc"].astype(int),
                                                                 mo.fillna(0).astype(int)])).to_numpy(),
                       index=X[M].index)
        St = St.join(tm.groupby(X[M]["loc"]).mean().rename("t_upload"))
        tres = {"n_localities": int(len(St)), "n_countries": int(St.iso3.nunique()),
                "t_min": float(St.t_ann.min()), "t_max": float(St.t_ann.max()), "t_median": float(St.t_ann.median()),
                "t_mean": float(St.t_ann.mean()), "tracks_with_upload_month": float(mo.notna().mean()),
                "corr_t_lpop": float(np.corrcoef(St.t_ann, St.lpop_ghsl)[0, 1])}
        for xcol, xt in (("t_ann", "annual"), ("t_upload", "upload_month")):
            for fe, ft in ((False, "pooled"), (True, "within")):
                d_ = St.dropna(subset=[xcol])
                Xm_ = d_[[xcol]].to_numpy(float)
                if fe:
                    Xm_ = np.column_stack([Xm_, pd.get_dummies(d_.iso3, drop_first=True, dtype=float).to_numpy()])
                bt, set_, _ = ols_cluster(d_["mean"].to_numpy(), Xm_, d_.iso3)
                r_ = {"slope": float(bt[1]), "se": float(set_[1]), "n_localities": int(len(d_)),
                      "n_countries": int(d_.iso3.nunique()), "p_one_sided": float(stats.norm.cdf(bt[1] / set_[1]))}
                r_.update(conv(10 * bt[1], 10 * set_[1], mean, sp, rng=RNG_T))      # per 10 degrees C
                if fe:
                    r_["countries_with_2plus"] = int((d_.iso3.value_counts() >= 2).sum())
                tres[f"{xt}_{ft}"] = r_
        rt_ = mr.row("temperature, annual, pooled", St, "t_ann")
        check(f"{M} temperature slope = model row", tres["annual_pooled"]["slope"], rt_["slope"], 1e-12, TLAB)
        res.setdefault("temperature", {})[M] = tres
        # with the centred annual mean temperature as a covariate (exploratory, added after the main results):
        # temperature correlates with population, so the population slope is shown net of it
        Sa = St.assign(t_c=St.t_ann - St.t_ann.mean())
        for fe, key in ((False, "temp_adj_pooled"), (True, "temp_adj_within")):
            Xm_ = Sa[["lpop_ghsl", "t_c"]].to_numpy(float)
            if fe:
                Xm_ = np.column_stack([Xm_, pd.get_dummies(Sa.iso3, drop_first=True, dtype=float).to_numpy()])
            ba, sea, _ = ols_cluster(Sa["mean"].to_numpy(), Xm_, Sa.iso3)
            r_ = {"slope": float(ba[1]), "se": float(sea[1]), "lo": float(ba[1] - 1.96 * sea[1]),
                  "hi": float(ba[1] + 1.96 * sea[1]), "n_localities": int(len(Sa)),
                  "n_countries": int(Sa.iso3.nunique()), "temperature_coef": float(ba[2]),
                  "temperature_se": float(sea[2]), "exploratory": True}
            r_.update(conv(r_["slope"], r_["se"], mean, sp, rng=RNG_TA))
            add_shares(r_, key, M, mean, sp, rng=RNG_TA)
            rows[key] = r_
        # crowding and city size (descriptive, added after the main results): does street crowding, which slows
        # pedestrians within a locality, rise with the population of the urban centre? Locality mean of log10
        # persons per minute of footage over the tracks of the main-row localities, against log10 population
        if M == "P_speed":
            lc = np.log10(X[M].persons_per_min.where(X[M].persons_per_min > 0))
            Sc = S1.join(lc.groupby(X[M]["loc"]).mean().rename("lcrowd"), how="inner").dropna(subset=["lcrowd"])
            bc, sec, _ = ols_cluster(Sc["lcrowd"].to_numpy(), Sc[["lpop_ghsl"]].to_numpy(float), Sc.iso3)
            res["crowding_population"] = {
                "n_localities": int(len(Sc)), "n_countries": int(Sc.iso3.nunique()),
                "corr_lcrowd_lpop": float(np.corrcoef(Sc.lcrowd, Sc.lpop_ghsl)[0, 1]),
                "slope": float(bc[1]), "se": float(sec[1]), "lo": float(bc[1] - 1.96 * sec[1]),
                "hi": float(bc[1] + 1.96 * sec[1]),
                "persons_per_min_median": float((10 ** Sc.lcrowd).median())}
        rob[M] = {"mean": mean, "rows": rows}
    res["robustness"] = rob
    res["classic_max_pop"] = CLASSIC_MAX_POP

    # ============================================================================== specification curve
    # Every estimate of the slope on log10 population already computed (the 18 main rows and the robustness rows of
    # the robustness table that are slopes on population), as a share of the classic relation (%), step frequency with
    # the literature and the lidar elasticity. Rows left out: the main row repeated (thr50, stature_without), density
    # (per tenfold density) and the quadratic term (not a slope). Choices per row: population, comparison, sample,
    # covariate, estimator.
    SPEC_MAIN = {"pooled_ghsl": ("GHSL", "pooled", "all", "none", "OLS"),
                 "pooled_map": ("mapping", "pooled", "all", "none", "OLS"),
                 "within_ghsl": ("GHSL", "within country", "all", "none", "OLS"),
                 "within_map": ("mapping", "within country", "all", "none", "OLS"),
                 "gdp_ghsl": ("GHSL", "pooled", "all", "GDP per head", "OLS"),
                 "gdp_map": ("mapping", "pooled", "all", "GDP per head", "OLS")}
    SPEC_ROB = {"thr30": ("GHSL", "pooled", ">= 30 tracks", "none", "OLS"),
                "thr100": ("GHSL", "pooled", ">= 100 tracks", "none", "OLS"),
                "mixed": ("GHSL", "pooled", "all", "none", "mixed model"),
                "no_suburbs": ("GHSL", "pooled", "without suburbs", "none", "OLS"),
                "below_classic_pooled": ("GHSL", "pooled", "below 3 million", "none", "OLS"),
                "below_classic_within": ("GHSL", "within country", "below 3 million", "none", "OLS"),
                "below1m_pooled": ("GHSL", "pooled", "below 1 million", "none", "OLS"),
                "below1m_within": ("GHSL", "within country", "below 1 million", "none", "OLS"),
                "composition": ("GHSL", "pooled", "all", "composition", "OLS"),
                "day_alone_pooled": ("GHSL", "pooled", "daytime, alone", "none", "OLS"),
                "day_alone_within": ("GHSL", "within country", "daytime, alone", "none", "OLS"),
                "channel_pooled": ("GHSL", "within channel", "all", "none", "OLS"),
                "channel_within": ("GHSL", "within channel and country", "all", "none", "OLS"),
                "stature_with": ("GHSL", "pooled", "all", "national height", "OLS"),
                "temp_adj_pooled": ("GHSL", "pooled", "all", "temperature", "OLS"),
                "temp_adj_within": ("GHSL", "within country", "all", "temperature", "OLS"),
                "between_ghsl": ("GHSL", "between countries", "all", "none", "OLS"),
                "between_map": ("mapping", "between countries", "all", "none", "OLS"),
                "iv_ghsl_by_map": ("GHSL", "pooled", "all", "none", "instrumented"),
                "iv_map_by_ghsl": ("mapping", "pooled", "all", "none", "instrumented")}
    CHOICES = ("population", "comparison", "sample", "covariate", "estimator")
    curve = []
    for M in MEAS:
        for src_rows, specs, kind in ((R[M]["rows"], SPEC_MAIN, "main"), (rob[M]["rows"], SPEC_ROB, "robustness")):
            for key, ch in specs.items():
                if key not in src_rows:
                    continue
                r_ = src_rows[key]
                if SPEED[M]:
                    col = "share" if kind == "main" else "share_speed"
                    conv_ = {"": (r_[col], r_[col + "_lo"], r_[col + "_hi"])}
                else:
                    conv_ = {t: (r_[f"share_{t}"], r_[f"share_{t}_lo"], r_[f"share_{t}_hi"]) for t in ("lit", "lidar")}
                row = {"measure": M, "row": key, "kind": kind, "n": int(r_["n_localities"]), **dict(zip(CHOICES, ch))}
                f_ = 100 if kind == "main" else 1        # main rows hold fractions, robustness rows per cent
                for t, (v, lo, hi) in conv_.items():
                    sfx = "" if t in ("", "lit") else "_lidar"
                    row.update({f"share{sfx}": f_ * v, f"share{sfx}_lo": f_ * lo, f"share{sfx}_hi": f_ * hi})
                curve.append(row)
    SC = pd.DataFrame(curve)
    check("specification curve: main rows", int((SC.kind == "main").sum()), 18, 0, "main results")
    check("specification curve: primary row = table", float(SC[(SC.measure == "P_speed") & (SC.row == "pooled_ghsl")]
                                                            .share.iloc[0]),
          100 * R["P_speed"]["rows"]["pooled_ghsl"]["share"], 1e-9, "main results")
    check("specification curve: robustness row = its table value (thr30, crossing speed)",
          float(SC[(SC.measure == "P_speed") & (SC.row == "thr30")].share.iloc[0]),
          rob["P_speed"]["rows"]["thr30"]["share_speed"], 1e-9, "robustness rows")
    check("specification curve: main and robustness rows on one scale (thr30 near the main row, crossing speed)",
          float(abs(SC[(SC.measure == "P_speed") & (SC.row == "thr30")].share.iloc[0] - SC.share.iloc[0]) < 10), 1.0,
          0, "robustness rows")
    excl = (SC.share_lo > 0) | (SC.share_hi < 0)
    res["specification_curve"] = {
        "rows": SC.to_dict("records"), "n": int(len(SC)), "n_excluding_zero": int(excl.sum()),
        "n_above_zero": int((SC.share_lo > 0).sum()), "n_below_zero": int((SC.share_hi < 0).sum()),
        "max_upper": float(SC.share_hi.max()), "max_upper_row": f"{SC.measure[SC.share_hi.idxmax()]}, "
                                                                f"{SC.row[SC.share_hi.idxmax()]}",
        "max_upper_lidar": float(SC.share_lidar_hi.fillna(SC.share_hi).max()),
        "max_point": float(SC.share.max()), "median_point": float(SC.share.median())}

    # ============================================================================== equivalence (TOST)
    # Each main row of the city-size table: 90 % interval of the share of the classic relation (quantiles 5 and 95 %
    # of the draws behind the table's share), equivalent within +-margin when the whole interval lies inside it
    # (two one-sided tests at alpha 0.05). Smallest margin with equivalence = max |90 % end|. The margin was set by
    # after the main results.
    EQ_MARGIN = 50.0
    eq = []
    for M in MEAS:
        for key, r_ in R[M]["rows"].items():
            for tag, col in ((("speed", "share"),) if SPEED[M] else (("lit", "share_lit"), ("lidar", "share_lidar"))):
                lo, hi = 100 * r_[col + "_lo05"], 100 * r_[col + "_up95"]
                check(f"equivalence {M} {key} {tag}: 90 % interval inside the 95 % interval",
                      float(lo >= 100 * r_[col + "_lo"] and hi <= 100 * r_[col + "_hi"]), 1.0, 0, "main results")
                ok = bool(-EQ_MARGIN < lo and hi < EQ_MARGIN)
                eq.append({"measure": M, "spec": key, "elasticity": tag, "n_localities": int(r_["n_localities"]),
                           "share": 100 * r_[col], "lo90": lo, "hi90": hi, "passes": ok,
                           "min_margin": max(abs(lo), abs(hi))})
    res["equivalence"] = {"margin": EQ_MARGIN, "rows": eq}

    # ============================================================================== Bayes factor for no relation
    # Exploratory, added after the main results. Normal approximation on the share scale (% of the classic
    # relation): likelihood N(share, SE), SE = (97.5 % - 2.5 % quantile of the table's draws) / 3.92. H0: share 0;
    # H1: half-normal prior on positive shares (the classic direction) with scale tau (100 %, and 50 % as a
    # sensitivity). BF01 = N(est; 0, SE) / (2 N(est; 0, sqrt(SE^2 + tau^2)) Phi(m / s)), m and s the posterior mean
    # and SD under the unrestricted normal prior.
    def bf01(est, se, tau):
        v = se ** 2 + tau ** 2
        post_sd = np.sqrt(se ** 2 * tau ** 2 / v)
        m1 = 2 * stats.norm.pdf(est, 0, np.sqrt(v)) * stats.norm.cdf(est * tau ** 2 / v / post_sd)
        return float(stats.norm.pdf(est, 0, se) / m1)

    for e_ in eq:
        M, key, tag = e_["measure"], e_["spec"], e_["elasticity"]
        col = "share" if tag == "speed" else f"share_{tag}"
        r_ = R[M]["rows"][key]
        se_sh = 100 * (r_[col + "_hi"] - r_[col + "_lo"]) / 3.92
        e_["se_share"] = se_sh
        for tau, nm in ((100.0, "bf01"), (50.0, "bf01_half")):
            e_[nm] = bf01(e_["share"], se_sh, tau)
            num = integrate.quad(lambda t: stats.norm.pdf(e_["share"], t, se_sh) * 2 * stats.norm.pdf(t, 0, tau),
                                 0, np.inf)[0]
            check(f"Bayes factor {M} {key} {tag} tau {tau:.0f}: closed form = numerical integral", e_[nm],
                  stats.norm.pdf(e_["share"], 0, se_sh) / num, 1e-6 * e_[nm], "main results")
    res["bayes_factor"] = {"scales": [100.0, 50.0], "rows": eq}

    # ============================================================================== published studies
    # Slopes of walking speed on log10 population in earlier studies, % of the study's mean speed per tenfold
    # population, as stored in reference_data/pace_population_studies.csv (with how each was obtained: reported,
    # converted or derived, and whether it reuses the data of Bornstein and Bornstein 1976).
    LLAB = "reference_data/pace_population_studies.csv"
    LS = pd.read_csv(ROOT / LLAB, dtype={"year": str})
    check("published studies: study identifiers unique", int(LS.study_id.duplicated().sum()), 0, 0, LLAB)
    both = LS.dropna(subset=["slope_m_s_per_tenfold", "mean_speed_m_s", "pct_per_tenfold"])
    check("published studies: % per tenfold = 100 slope / mean speed (largest difference, points)",
          float((100 * both.slope_m_s_per_tenfold / both.mean_speed_m_s - both.pct_per_tenfold).abs().max()), 0,
          0.06, LLAB)
    ci_ = both.dropna(subset=["slope_lo", "slope_hi", "pct_per_tenfold_lo", "pct_per_tenfold_hi"])
    check("published studies: CI in % = 100 CI of the slope / mean speed (largest difference, points)",
          float(pd.concat([(100 * ci_.slope_lo / ci_.mean_speed_m_s - ci_.pct_per_tenfold_lo).abs(),
                           (100 * ci_.slope_hi / ci_.mean_speed_m_s - ci_.pct_per_tenfold_hi).abs()]).max()), 0,
          0.06, LLAB)
    withci = LS.dropna(subset=["pct_per_tenfold", "pct_per_tenfold_lo", "pct_per_tenfold_hi"])
    outside = ((withci.pct_per_tenfold < withci.pct_per_tenfold_lo) |
               (withci.pct_per_tenfold > withci.pct_per_tenfold_hi))
    check("published studies: estimate inside its interval", int(outside.sum()), 0, 0, LLAB)
    check("published studies: reuse of the classic data given for every row",
          int((~LS.reuses_bornstein_data.isin(["yes", "no"])).sum()), 0, 0, LLAB)
    lit = LS.dropna(subset=["pct_per_tenfold"]).copy()
    # year for the order: the latest year named in the year field, else in the identifier

    def year_order(year, study_id):
        yr = r"(?:19|20)\d\d"
        years = re.findall(yr, "" if pd.isna(year) else str(year)) or re.findall(yr, study_id)
        return max(int(y) for y in years)

    lit["year_order"] = [year_order(a, b) for a, b in zip(lit.year, lit.study_id)]
    lit = lit.sort_values(["year_order", "study_id"])
    pr, wi = R["P_speed"]["rows"]["pooled_ghsl"], R["P_speed"]["rows"]["within_ghsl"]
    res["published_studies"] = {
        "source": LLAB, "rows": lit[["study_id", "authors", "year", "year_order", "n_places", "pop_min", "pop_max",
                                     "value_type", "pct_per_tenfold", "pct_per_tenfold_lo", "pct_per_tenfold_hi",
                                     "reuses_bornstein_data", "verified"]].to_dict("records"),
        "studies_listed": int(len(LS)), "own_primary": {k: pr[k] for k in ("real_pct", "real_pct_lo", "real_pct_hi")},
        "own_within": {k: wi[k] for k in ("real_pct", "real_pct_lo", "real_pct_hi")},
        "classic_pct_at_own_mean": R["classic_pct_per_tenfold_at_mean"]}

    # ============================================================================== controls

    def within_video_ctrl(T, col, covs):
        """within_video() with covariates held (Frisch-Waugh within video); SE clustered by video."""
        d = T.dropna(subset=[col, "y", *covs]).copy()
        for c in [col, "y", *covs]:
            d[c + "_d"] = d[c] - d.groupby("video")[c].transform("mean")
        Z = d[[c + "_d" for c in covs]].to_numpy(float)
        P = Z @ np.linalg.lstsq(Z, np.column_stack([d[col + "_d"], d["y_d"]]), rcond=None)[0]
        x = d[col + "_d"].to_numpy() - P[:, 0]
        y = d["y_d"].to_numpy() - P[:, 1]
        keep = d.groupby("video")[col + "_d"].transform(lambda z: np.abs(z).max()).to_numpy() > 1e-12
        x, y, v = x[keep], y[keep], d.video.to_numpy()[keep]
        b = (x * y).sum() / (x ** 2).sum()
        e = y - b * x
        gs = pd.factorize(v)[0]
        Gn = gs.max() + 1
        sc = np.bincount(gs, x * e)
        se = np.sqrt((sc ** 2).sum() / (x ** 2).sum() ** 2 * Gn / (Gn - 1))
        return float(b), float(se), int(keep.sum()), int(pd.Series(v).nunique()), int(Gn)

    ctl = {}
    for M in MEAS:
        sp = SPEED[M]
        model = data.model(real=sp)
        Xm = X[M].copy()
        mean = float(Xm.y.mean())
        rows = {}
        if M != "sf_v2_footpath":
            Xk = Xm.merge(K, on=["segment", "track"], how="left")
            Xk = Xk[Xk.frames > 0]
            if not sp:
                Xk = Xk[Xk.ids == "joined"]
            dur = "duration_s" if sp else "dur_s"
            stc = src.csv("city_size/controls_P_speed.csv") if sp else src.csv(f"city_size/controls_{M}.csv")
            for rule in ("primary", "strict", "loose"):
                b, se, n, nv, G_ = within_video(Xk, f"comp_{rule}", "video")
                rows[f"companion_{rule}"] = {"b": b, "se": se, "n": n, "videos": nv}
                s = stc[(stc.control == f"6b companion ({rule}) vs not, video FE, all P") & (stc.cluster == "video")]
                check(f"{M} companion {rule}", b, float(s.iloc[0].b), 5e-6, src.label("city_size/controls_P_speed.csv")
                      if sp else f"results/full_run/city_size/controls_{M}.csv")
            Xa = Xk[(Xk.comp_primary == 1) | (Xk.any_near_loose == 0)]
            b, se, n, nv, G_ = within_video(Xa, "comp_primary", "video")
            rows["companion_vs_alone"] = {"b": b, "se": se, "n": n, "videos": nv}
            b0, se0, *_ = within_video(Xk, "comp_primary", "video")
            b, se, n, nv, G_ = within_video_ctrl(Xk, "comp_primary", ["median_height", dur])
            rows["companion_held"] = {"b": b, "se": se, "n": n, "videos": nv, "held": ["median box height",
                                                                                       "duration"]}
            res.setdefault("companion_share", {})[M] = {r_: float(Xk[f"comp_{r_}"].mean()) for r_ in ("primary",
                                                                                                      "strict",
                                                                                                      "loose")}
        Xm["lcrowd"] = np.log10(Xm.persons_per_min.where(Xm.persons_per_min > 0))
        b, se, n, nv, G_ = within_video(Xm, "lcrowd", "video")
        rows["crowding_video"] = {"b": b, "se": se, "n": n, "videos": nv}
        b, se, n, nv, G_ = within_video(Xm, "lcrowd", "video", fe="loc")
        rows["crowding_locality"] = {"b": b, "se": se, "n": n, "videos": nv}
        check(f"{M} crowding video FE (vs main_results.py)", rows["crowding_video"]["b"],
              R[M]["controls"]["crowding_video_fe"]["b"], 1e-12, "main results")
        for k_, r_ in rows.items():      # crowding: between segments (= contexts); companion: within segment
            r_.update(conv(r_["b"], r_["se"], mean, sp, "between" if k_.startswith("crowding") else "within"))
            r_["p_one_sided"] = float(stats.norm.cdf(r_["b"] / r_["se"]))
        q = src.json(SJSON[M])["after_plan_crowding"]["quintiles_within_locality"]
        rows["crowding_quintiles"] = {"values": q, "pct": [100 * v / mean / (KB if sp else 1) for v in q]}
        ctl[M] = {"mean": mean, "rows": rows}
    res["controls"] = ctl
    res["waymo_companion"] = src.json("lidar/waymo_companion.json")

    # ============================================================================== income and field studies
    wr = src.csv("wealth/wealth_rows.csv")
    WM = {"P_speed": "speed P", "sf_v2_crossers": "v2 crossers", "sf_v2_footpath": "v2 footpath"}
    WROWS = [("alone", "1 alone"), ("population", "2a + log10 pop GHSL"), ("stature", "3 + national mean height"),
             ("valid_share", "4 + valid/reliable share"), ("crowding", "5 + log10 crowding"),
             ("night_year", "6 + night share + upload year"), ("latitude", "7 + |latitude| (climate stand-in)"),
             ("continent", "8 + region (continent) FE"), ("all", "9 all of 2a, 3-7")]
    res["income_rows"] = {}
    for M in MEAS:
        rows = {label: wr[(wr.measure == WM[M]) & (wr.row == label)].iloc[0]
                for label in [lab for _, lab in WROWS] + ["10 country means, unweighted"]}
        countries = rows["10 country means, unweighted"]
        res["income_rows"][M] = {
            **{k: {c: (None if pd.isna(v) else float(v))
                   for c, v in rows[lab][["n", "countries", "pct", "pct_lo", "pct_hi"]].items()} for k, lab in WROWS},
            "spearman_country": float(countries.spearman), "n_countries_spearman": int(countries.n)}
    # crossing speed in real units (common-shift constant; computed once in main_results.py, key "wealth")
    for k, lab in WROWS:
        w_ = R["wealth"][f"speed P|{lab}"]
        res["income_rows"]["P_speed"][k].update({q: w_[q] for q in ("real_pct", "real_pct_lo", "real_pct_hi",
                                                                    "constant")})
        check(f"income rows, speed, {k}: real x constant = as estimated", w_["real_pct"] * KB,
              res["income_rows"]["P_speed"][k]["pct"], 1e-9, src.label("wealth/wealth_rows.csv"))
    f5 = src.json("field/wiseman_P_speed.json")
    res["field"] = {"P_speed": {**f5["P_speed"], "source": src.label("field/wiseman_P_speed.json")}}
    for M, f in (("sf_v2_crossers", "wiseman_sf_v2_crossers.json"), ("sf_v2_footpath", "wiseman_sf_v2_footpath.json")):
        j = src.json(f"field/{f}")["Wiseman 2006"]
        res["field"][M] = {**j, "source": f"results/full_run/field/{f}"}
    res["field"]["n_wiseman"] = f5["n_field"]
    # Levine and Norenzayan 1999 (31 countries) and the pooled Wiseman + Levine test (within-study ranks), run by
    # tools/full_run/field_speeds/levine.py (the matching file was written before the first join).
    # Its Wiseman rows must equal the ones above (RNG re-seeded per test).
    for M in ("P_speed", "sf_v2_crossers", "sf_v2_footpath"):
        f3 = f"field/levine_{M}.json"
        j = src.json(f3)
        levine = src.label(f3)
        for q in ("rho", "p_one_sided_positive"):
            check(f"field {M}: Wiseman {q} in the Levine run = own run", j["Wiseman 2006"][q], res["field"][M][q],
                  1e-12, levine)
        for i in (0, 1):
            check(f"field {M}: Wiseman CI[{i}] in the Levine run = own run", j["Wiseman 2006"]["ci95"][i],
                  res["field"][M]["ci95"][i], 1e-12, levine)
        res["field"][M]["levine"] = {**j["Levine 1999"], "source": levine}
        res["field"][M]["pooled"] = {**j["pooled_within_study_ranks"], "source": levine}
        if M == "P_speed":
            res["field"]["levine_internal"] = {k: j[k] for k in j if k.startswith("levine_")} | {"source": levine}
    res["field"]["n_levine"] = int(src.json("field/levine_P_speed.json")["studies"]["Levine 1999"])

    # ============================================================================== region and income group
    wb = src.csv("economy/world_bank_gdp_per_head_2005_2024.csv.gz")
    wb = wb[(wb.indicator == "NY.GDP.PCAP.CD") &
            (wb.year <= 2023)].dropna(subset=["value"]).sort_values("year").groupby("iso3").last()

    def income(v):
        if pd.isna(v):
            return "Not classified"
        return "Low" if v <= 1145 else "Lower-middle" if v <= 4515 else "Upper-middle" if v <= 14005 else "High"

    loc = data.info.reindex(ids983)[["locality", "country", "iso3", "continent", "lat", "lon", "ucdb_pop",
                                     "population_locality", "lpop_ghsl"]].copy()
    loc["income_standin"] = loc.iso3.map(wb.value).map(income)
    # the official World Bank classification for FY2025 (2023 GNI per head, Atlas method), CLASS.xlsx converted
    # to csv by tools/full_run/population_income/income_groups.py; Venezuela is unclassified there.
    WBC = src.csv("economy/world_bank_income_groups.csv", keep_default_na=False)
    WBC = WBC[WBC.Code.str.len() == 3].set_index("Code")["Income group"]
    GRP = {"Low income": "Low", "Lower middle income": "Lower-middle", "Upper middle income": "Upper-middle",
           "High income": "High"}
    loc["income"] = loc.iso3.map(WBC).map(GRP).fillna("Not classified")
    for M in MEAS:
        loc[f"tracks_{M}"] = ALL[M].n.reindex(loc.index).fillna(0).astype(int)
        loc[f"in50_{M}"] = loc.index.isin(L50[M].index)
    loc.index.name = "id"
    loc.to_csv(src.output / "data" / "sample_localities.csv")
    check("localities with any speed track (all in the 983)", int((loc.tracks_P_speed > 0).sum()),
          int(ALL["P_speed"].index.isin(ids983).sum()), 0, src.label("crossings/reliable_crossings.csv.gz"))
    by_group = {}
    for dim in ("continent", "income"):
        out = []
        for gname, g in loc.groupby(dim):
            r_ = {"group": gname, "localities": int(len(g)), "countries": int(g.iso3.nunique())}
            for M in MEAS:
                r_[f"loc50_{M}"] = int(g[f"in50_{M}"].sum())
                r_[f"tracks_{M}"] = int(g[f"tracks_{M}"].sum())
            out.append(r_)
        by_group[dim] = out
    res["sample_by_region"] = by_group
    res["income_rule"] = ("World Bank country classification by income, FY2025 (2023 GNI per head, Atlas method; "
                          "CLASS.xlsx)")
    res["income_unclassified_countries"] = sorted(loc[loc.income == "Not classified"].iso3.unique().tolist())
    _dif = loc[loc.income != loc.income_standin]
    res["income_vs_standin"] = {"localities_differing": int(len(_dif)),
                                "countries_differing": int(_dif.iso3.nunique()),
                                "countries": sorted(_dif.iso3.unique().tolist())}

    # ============================================================================== crossers against footpath walkers
    Lc, Lf = L50["sf_v2_crossers"], L50["sf_v2_footpath"]
    both = Lc[["mean", "iso3"]].join(Lf[["mean"]], rsuffix="_f", how="inner").dropna()
    dpct = 100 * (both["mean"] / both["mean_f"] - 1)
    bb, sb, _ = ols_cluster(dpct.to_numpy(), np.zeros((len(both), 0)), both.iso3)
    res["cross_vs_foot"] = {"n": int(len(both)), "countries": int(both.iso3.nunique()), "pct": float(bb[0]),
                            "pct_lo": float(bb[0] - 1.96 * sb[0]), "pct_hi": float(bb[0] + 1.96 * sb[0]),
                            "mean_cross": float(both["mean"].mean()), "mean_foot": float(both.mean_f.mean()),
                            "definition": "mean over localities with >= 50 tracks in both of 100 (crossers / footpath "
                            "- 1); CI clustered by country"}

    # ============================================================================== numbers shown in the figures
    pn = {"fig_sample_mixed_tracks": {M: R[M]["extra"]["mixed"]["n_tracks"] for M in MEAS},
          "fig_sample_a_speed": int(L50["P_speed"].shape[0]),
          "fig_sample_a_sf_only": int(len((set(L50["sf_v2_crossers"].index) | set(L50["sf_v2_footpath"].index)) -
                                          set(L50["P_speed"].index))),
          "fig_sample_a_other": int(len(set(ids983) - set(L50["P_speed"].index) - set(L50["sf_v2_crossers"].index) -
                                        set(L50["sf_v2_footpath"].index)))}
    for M in MEAS:
        pn[f"fig_sample_b_{M}"] = int(len(L50[M]))
        pn[f"fig_sample_b_{M}_ghsl"] = int(L50[M].ucdb_pop.notna().sum())
        pn[f"fig_sample_c_{M}"] = int(len(ALL[M]))
    res["panel_n"] = pn

    # ============================================================================== individual against locality
    # variation
    # Lidar walking speed of the calibration's tracks (Waymo out-of-sample 193 + Argoverse 2 primary window 30): SD
    # between
    # pedestrians, pooled and within recording (log), with a bootstrap over recordings and logs within each dataset
    # (the calibration's count). Set beside the SD of locality means in real units (common-shift constant): observed,
    # and net of sampling noise. Sensitivity of the variance shares (crossing speed): the between-segment components
    # (video, locality, country) scaled by (AD / common-shift constant)^2 against the track component;
    # measurement-error share of single estimates on the lidar tracks.
    li = dict(lidar["individual_variation"])
    rel = R["P_speed"]["reliability"]
    sd_loc_obs = float(L50["P_speed"]["mean"].std()) / KB
    sd_loc_true = rel["true_sd_of_means"] / KB
    check("SD of locality means / common-shift constant (vs main_results.py sdSpeedReal)", sd_loc_obs,
          R["P_speed"]["real_sd_of_means"], 1e-9, "main results")
    li["sd_loc_real_obs"], li["sd_loc_real_true"] = sd_loc_obs, sd_loc_true
    for tag, s_ in (("obs", sd_loc_obs), ("true", sd_loc_true)):
        for w_ in ("pooled", "within"):
            v = li[f"sd_{w_}"]["value"]
            li[f"var_ratio_{w_}_{tag}"] = {"value": v ** 2 / s_ ** 2,
                                           "ci95": [float(q ** 2 / s_ ** 2) for q in li[f"sd_{w_}"]["ci95"]],
                                           "note": "CI carries the lidar bootstrap only (locality SD fixed)"}
    vs = R["P_speed"]["extra"]["variance_shares"]
    vt = R["P_speed"]["extra"]["variance_total"]
    f2 = (WS / KB) ** 2      # within-segment / between-segment constant
    comp = {"track": vs["track"], **{k: vs[k] * f2 for k in ("video", "locality", "country")}}
    tot = sum(comp.values())
    sc = {k: v / tot for k, v in comp.items()}
    # measurement error in absolute terms against the CROWD track component (both as estimated, m/s squared)
    var_track_abs = vs["track"] * vt
    li["variance_share_sensitivity"] = {"factor": f2, "shares_scaled": sc, "shares_as_estimated": vs,
                                        "moves_pp": {k: 100 * (sc[k] - vs[k]) for k in sc},
                                        "max_move_pp": float(max(abs(100 * (sc[k] - vs[k])) for k in sc)),
                                        "var_track_as_estimated": var_track_abs, "var_total_as_estimated": vt,
                                        "lidar_var_err_over_crowd_track_var":
                                            li["var_err_r2"]["value"] / var_track_abs}
    res["individual_vs_locality"] = li
    return save_json(res, src.output / "robustness_results.json")

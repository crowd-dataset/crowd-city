"""Second part of the results: sample facts, selection funnel, populations, GHSL match, classes, between-country
and log-difference rows, and the contents of the supplementary tables 1-7 (keys ed1-ed7). Run after main_results.py.

Writes output/results_robustness.json, output/data/sample_localities.csv and appends its checks to
output/reproduction.csv (written fresh by main_results.py).

Definitions:
- % per tenfold = 100 b / mean of the measure's locality means at >= 50 tracks (one denominator for all robustness
  rows of a measure); speed in real units = / AD (calibration.json, pooled), AD log-normal draws carried.
- Income group: World Bank thresholds for FY2025 (GNI per head, Atlas, 2023 US$: low <= 1,145; lower-middle
  1,146-4,515; upper-middle 4,516-14,005; high > 14,005) applied to the country's GDP per head in current US$
  (NY.GDP.PCAP.CD, latest year <= 2023). A stand-in: GDP, not GNI. The tables use the official classification; the
  stand-in is kept as a comparison.
- Companion with box height and duration held: Frisch-Waugh within video (y and the companion indicator residualised
  on video-demeaned median box height and duration), SE clustered by video as within_video().
"""
import json
import re

import numpy as np
import pandas as pd

import shared as C
from shared import NS, info, load_measure, ols_cluster
from paths import INPUTS

OUT = C.BUILD
CLASSIC_MAX_POP = 3e6     # upper population of the classic study's places
R = json.load(open(OUT / "results_main.json"))
AD = C.AD
ND = C.CAL["draws"]
ADD = np.exp(np.random.default_rng(20261219).normal(C.CAL["lognormal_mu"], C.CAL["lognormal_sigma"], ND))
# between localities/videos (robustness rows, classes, crowding) the common-shift constant; within a video
# (companion) the average derivative. Same seed as ADD, so the draws share their standard normals.
KB = C.KAPPA
KBD = C.const_draws("between", 20261219)
WS, WSD = C.WS, C.const_draws("within", 20261219)   # within-segment constant (dashcam)
CONV = {"between": (KB, KBD), "within": (WS, WSD)}
CLASSIC = 0.86 * C.FT
LIT = R["literature"]
EPS_L = LIT["eps_lit"]
RNG = np.random.default_rng(20261220)
LN10 = np.log(10)
res = {}
repro = []


def check(name, build, reported, tol, source):
    ok = bool(np.isclose(build, reported, rtol=0, atol=tol))
    repro.append({"quantity": name, "build": build, "reported": reported, "abs_diff": abs(build - reported),
                  "tol": tol, "ok": ok, "source": source})


def conv(b, se, mean, speed, kind="between"):
    """% of mean per unit x, with CI; speed in real units (/constant of the kind, its draws)."""
    if speed:
        a_, dd_ = CONV[kind]
        d = 100 * RNG.normal(b, se, ND) / dd_ / mean
        return {"pct": 100 * b / a_ / mean, "pct_lo": float(np.quantile(d, .025)),
                "pct_hi": float(np.quantile(d, .975)), "constant": kind}
    return {"pct": 100 * b / mean, "pct_lo": 100 * (b - 1.96 * se) / mean, "pct_hi": 100 * (b + 1.96 * se) / mean}


def conv_ci(b, lo, hi, mean, speed):
    """Rows with a bootstrap CI and no SE (instrument rows): CI ends converted with the constant at its point value."""
    k = 100 / mean / (KB if speed else 1)
    return {"pct": b * k, "pct_lo": lo * k, "pct_hi": hi * k}


MEAS = list(C.MEASURES)
SPEED = {M: M == "P_speed" for M in MEAS}
STORED = {"P_speed": C.SP["rows"], "sf_v2_crossers": INPUTS / "city_size/rows_sf_v2_crossers.csv",
          "sf_v2_footpath": INPUTS / "city_size/rows_sf_v2_footpath.csv"}
SJSON = {"P_speed": C.SP["json"], "sf_v2_crossers": INPUTS / "city_size/results_sf_v2_crossers.json",
         "sf_v2_footpath": INPUTS / "city_size/results_sf_v2_footpath.json"}

# ============================================================================== data set facts
MT = pd.read_csv(INPUTS / "crossings/speed_by_locality.csv")
first = json.load(open(INPUTS / "step_frequency/first_pass_summary.json"))
v2s = json.load(open(INPUTS / "step_frequency/tables_summary.json"))
SS2 = pd.read_csv(INPUTS / "step_frequency/segment_stats_v2.csv.gz")
nall = SS2.groupby("measure").n_all.sum()
mp = pd.read_csv(INPUTS / "localities/mapping.csv")
ids983 = [int(k) for k in json.load(open(INPUTS / "footage/analysed_localities.json"))["places"]]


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
stems1 = pd.read_csv(INPUTS / "step_frequency/segment_stats_v1.csv.gz", usecols=["stem"]).stem.drop_duplicates()
k1 = stems1.str.rsplit("_", n=2)
keys1 = k1.str[0] + "_" + k1.str[1]
check("person-track segments found in the mapping", float(keys1.isin(SEG.key).mean()), 1.0, 0,
      "inputs/localities/mapping.csv")
segP = SEG[SEG.key.isin(set(keys1))]
P_ALL = pd.read_csv(C.SP["table"], dtype={"video": str, "track": str})
picks = pd.read_csv(C.SP["picks"], usecols=["valid"])
check("picks (road rule)", len(picks), MT.detected_crossing_tracks.sum(), 0, "inputs/crossings/speed_by_locality.csv")
# the by-city table counts at the name's rate; plus gained and minus lost in the replay at the exact rate
_rt = pd.read_csv(INPUTS / "crossings/exact_rate_replay.csv.gz", usecols=["segment", "track", "kind", "status"],
                  dtype=str)
_net = int((_rt[_rt.kind == "exact"].status == "valid").sum()) - int((_rt[_rt.kind == "name"].status == "valid").sum())
check("reliable speeds (by-city table + net change of the replay)", int(picks.valid.sum()),
      int(MT.reliable_metric_speed_tracks.sum()) + _net, 0, "inputs/crossings/speed_by_locality.csv; "
      "inputs/crossings/exact_rate_replay.csv.gz")
check("P table rows = reliable", len(P_ALL), int(picks.valid.sum()), 0, C.SP_SRC["table"])
data = {"localities": int(len(MT)), "countries": int(MT.country.nunique()), "localities_indexed": 1000,
        "segments_with_detections": int(MT.source_videos.sum()),
        "videos_unique_mapping": int(SEG[SEG.id.isin(ids983)].video.nunique()),
        "person_tracks_tracker": int(MT.person_tracks.sum()), "sf_files": first["files_done"],
        "sf_person_tracks": first["tracks"], "sf_crossers": first["crossers"],
        "sf_footpath_ge3s": first["walkers_ge3s"], "sf_population_riders_out": v2s["v2"]["tracks_in_population"],
        "segments_with_person_tracks": int(len(segP)), "videos_with_person_tracks": int(segP.video.nunique()),
        "hours_with_person_tracks": float((segP.end - segP.start).sum() / 3600), "segments_listed_983": int(len(SEG)),
        "hours_listed_983": float((SEG.end - SEG.start).sum() / 3600), "P_videos_after_limit": None}
res["data"] = data

# footage actually processed = the detection files (one per segment), listed with their frame range by
# segment_frames.py
# (parquet statistics, no data read).
# Hours = mapping duration (end - start) of each processed segment of the 983 localities; the detected frame span
# ((last - first frame + 1) / fps) is kept as a check (lower bound: frames without any detection at the ends).
SF_ = pd.read_csv(INPUTS / "footage/segment_frames.csv.gz")
_k = SF_.stem.str.rsplit("_", n=2)
SF_["key"] = _k.str[0] + "_" + _k.str[1]
SF_["span_s"] = (SF_.f_max - SF_.f_min + 1) / SF_.fps
SP_ = SF_.merge(SEG[["key", "id", "start", "end"]], on="key", how="inner")
SP_["dur_s"] = SP_.end - SP_.start
check("processed segments: one mapping segment each", int(SP_.key.duplicated().sum()), 0, 0,
      "segment_frames_fin.csv.gz")
hl = SP_.groupby("id").dur_s.sum() / 3600
data.update({"processed_files": int(len(SF_)), "processed_segments_983": int(len(SP_)),
             "processed_files_outside_983": int(len(SF_) - len(SP_)),
             "processed_files_empty": int((SP_.rows == 0).sum()), "hours_processed": float(SP_.dur_s.sum() / 3600),
             "hours_processed_detected_span": float(SP_.span_s.sum() / 3600),
             "span_over_duration_median": float((SP_.span_s / SP_.dur_s).median()),
             "processed_localities": int(SP_.id.nunique()),
             "processed_videos": int(SP_.key.str.rsplit("_", n=1).str[0].nunique()),
             "hours_per_locality_median": float(hl.median()), "hours_per_locality_min": float(hl.min()),
             "hours_per_locality_max": float(hl.max()), "hours_per_locality_mean": float(hl.mean())})
hl.rename("hours").to_csv(OUT / "data" / "hours_per_locality.csv")
# hours against the cap. The footage draw of the final pass reproduced with the project's code and the run's
# settings (upstream/crossings/selection_draw.py): each locality's segments in a seeded random
# order, segments without a detection file skipped, the last drawn segment cut to the remaining budget (the worker
# trims
# its frames). The file hours above count whole files, also files that were never drawn.
DRW = pd.read_csv(INPUTS / "footage/selection_draw.csv.gz")
DJ = json.load(open(INPUTS / "footage/selection_draw.json"))
CAP = DJ["config"]["max_footage_hours_per_city"]
check("drawn segments all have a processed file", int((~DRW.key.isin(SP_.key)).sum()), 0, 0, "selection_draw.csv.gz")
undrawn = SP_[~SP_.key.isin(DRW.key)]
_cf = pd.read_csv(INPUTS / "crossings/crossings_on_road.csv.gz", usecols=["segment"],
                  dtype=str).segment.drop_duplicates()
_ck = set(_cf.str.rsplit("_", n=1).str[0])
check("crossing segments outside the reproduced draw", len(_ck - set(DRW.key)), 0, 0, "crossings_final.csv.gz")
check("undrawn files with a crossing", len(_ck & set(undrawn.key)), 0, 0, "crossings_final.csv.gz")
hd = DRW.groupby("id").dur_drawn_s.sum() / 3600
over = hl[hl > CAP]
cut = DRW.dur_full_s - DRW.dur_drawn_s
check("file hours = drawn full + undrawn (per locality)",
      float((hl - (DRW.groupby("id").dur_full_s.sum() / 3600).reindex(hl.index).fillna(0) -
             (undrawn.groupby("id").dur_s.sum() / 3600).reindex(hl.index).fillna(0)).abs().max()), 0, 1e-9,
      "selection_draw.csv.gz")
data.update({"cap_hours": CAP, "hours_analysed": float(hd.sum()), "hours_per_locality_max_analysed": float(hd.max()),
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
X = {M: load_measure(M) for M in MEAS}
L50 = {M: NS["loc_table"](X[M], 50) for M in MEAS}
ALL = {M: NS["loc_table"](X[M], 1) for M in MEAS}
data["P_videos_after_limit"] = int(X["P_speed"].video.nunique())
T2 = pd.read_csv(INPUTS / "step_frequency/tracks_v2.csv.gz", usecols=["loc", "crosser"])
fun = {}
fun["P_speed"] = [("road-rule crossing picks", int(len(picks))),
                  ("analysed (speed attempted)", int(MT.analysed_crossing_tracks.sum())),
                  ("reliable speed", int(picks.valid.sum())),
                  ("after the drive limit", int(len(X["P_speed"]))),
                  ("in localities with >= 50", int(L50["P_speed"].n.sum()))]
for M, cr, tracked, pop, valid in (("sf_v2_crossers", True, first["crossers"], int(nall["crossers"]),
                                    v2s["v2"]["valid_crossers"]), ("sf_v2_footpath", False, first["walkers_ge3s"],
                                                                   int(nall["other"]), v2s["v2"]["valid_footpath"])):
    fun[M] = [("person tracks of the measure" + ("" if cr else " (>= 3 s)"), tracked), ("riders left out", pop),
              ("valid step frequency (v2)", valid),
              ("with a locality", int((T2.crosser.astype(bool) == cr).where(T2["loc"].notna(), False).sum())),
              ("after the drive limit", int(len(X[M]))), ("in localities with >= 50", int(L50[M].n.sum()))]
for M in MEAS:
    check(f"{M} tracks after drive limit", fun[M][-2][1], R[M]["tracks_after_drive_limit"], 0, "results_main.json")
    check(f"{M} tracks in >= 50", fun[M][-1][1], R[M]["tracks_in_50"], 0, "results_main.json")
res["funnel"] = {M: [{"step": s, "n": n, "share_out": (None if i == 0 else 1 - n / fun[M][i - 1][1])}
                     for i, (s, n) in enumerate(fun[M])] for M in MEAS}

G = pd.read_csv(INPUTS / "localities/ghsl_match.csv").set_index("id")
pops, match = {}, {}
for M in MEAS:
    L = L50[M]
    p = {}
    for dfn, col in (("ghsl", "ucdb_pop"), ("mapping", "population_locality")):
        v = L[col].where(L[col] > 0).dropna()
        p[dfn] = {"n": int(len(v)), "min": float(v.min()), "median": float(v.median()), "max": float(v.max())}
    pops[M] = p
    g = G.reindex(L.index)
    match[M] = {"n": int(len(L)), **{k: int((g.match == k).sum()) for k in ("contains", "nearest_within_10km",
                                                                            "unmatched")},
                "suburbs": int(L.suburb.astype(bool).sum()),
                "shared_centres": int(g.ucdb_id.dropna().duplicated(keep=False).sum()),
                "median_distance_nearest_km": float(g.distance_km[g.match == "nearest_within_10km"].median())}
    check(f"{M} GHSL matched localities", match[M]["contains"] + match[M]["nearest_within_10km"],
          R[M]["localities_ghsl"], 0, "results_main.json")
g983 = G.reindex(ids983)
match["all_983"] = {"n": 983, **{k: int((g983.match == k).sum()) for k in ("contains", "nearest_within_10km",
                                                                           "unmatched")},
                    "median_distance_nearest_km": float(g983.distance_km[g983.match ==
                                                                         "nearest_within_10km"].median())}
p983 = info.reindex(ids983)
pops["all_983"] = {dfn: {"n": int(v.notna().sum()), "min": float(v.min()), "median": float(v.median()),
                         "max": float(v.max())} for dfn, v in (("ghsl", p983.ucdb_pop.where(p983.ucdb_pop > 0)),
                                                               ("mapping",
                                                                p983.population_locality.where(
                                                                    p983.population_locality > 0)))}
res["populations"], res["ghsl_match"] = pops, match

# ============================================================================== classes (from results_main.json) in %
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
EPS_W_DRAWS = np.load(OUT / "data" / "eps_lidar_draws.npy")
EPS_W = R["lidar_elasticity"]["eps_reverse"]
CLASSIC_PCT = R["classic_pct_per_tenfold_at_mean"]     # classic slope, % of our mean speed per tenfold
RNG_SH = np.random.default_rng(20261226)


def add_shares(r_, key, M, mean, sp):
    """Share (in %) of the classic relation of a robustness row = its % per tenfold in speed terms / classic % per
    tenfold.
    Speed: real % (common-shift constant, draws carried). Step frequency: % x elasticity (literature, fixed; lidar,
    bootstrap draws). The main row (thr50) takes the main table's shares, so one row has one value. The quadratic
    row (per tenfold squared) has no share."""
    if key == "quadratic":
        return
    if key == "thr50":
        m = R[M]["rows"]["pooled_ghsl"]
        for tag, src in ((("speed", "share"),) if sp else (("lit", "share_lit"), ("lidar", "share_lidar"))):
            for q in ("", "_lo", "_hi"):
                r_[f"share_{tag}{q}"] = 100 * m[src + q]       # results_main.json shares are fractions
        return
    if "se" in r_ and r_.get("se") is not None:
        bd = RNG_SH.normal(r_["slope"], r_["se"], ND)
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


# ============================================================================== robustness rows (ed2),
# between-country,
# log difference
rob = {}
for M in MEAS:
    sp = SPEED[M]
    C.set_globals(real=sp)
    L = L50[M]
    S1 = L.dropna(subset=["lpop_ghsl"])
    mean = float(L["mean"].mean())
    st = pd.read_csv(STORED[M])
    sj = json.load(open(SJSON[M]))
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
        r_ = NS["row"](key, cm, xx)
        lab = f"A2 between countries, country means, {xx} ({'R1 sample' if base is S1 else 'own'}) (after plan)"
        s = st[st.row == lab].iloc[0]
        check(f"{M} {key} slope", r_["slope"], float(s.slope), 5e-6, C.label(STORED[M]))
        rows[key] = r_
    both = L.dropna(subset=["lpop_ghsl", "lpop_map"])
    dd = both.assign(ldiff=both.lpop_ghsl - both.lpop_map)
    r_ = NS["row"]("ldiff", dd, "ldiff")
    s = st[st.row == "A3 log10 GHSL - log10 mapping (after plan)"].iloc[0]
    check(f"{M} log-difference slope", r_["slope"], float(s.slope), 5e-6, C.label(STORED[M]))
    rows["log_difference"] = r_
    # population range of the classic study (cut-off one constant) and 1 million; curvature
    for cut, tag in ((CLASSIC_MAX_POP, "below_classic"), (1e6, "below1m")):
        Sx = S1[S1.ucdb_pop < cut]
        rows[f"{tag}_pooled"] = NS["row"](f"{tag} pooled", Sx, "lpop_ghsl")
        rows[f"{tag}_within"] = NS["row"](f"{tag} within", Sx, "lpop_ghsl", fe=True)
    xc = S1.lpop_ghsl - S1.lpop_ghsl.mean()
    bq, seq, _ = ols_cluster(S1["mean"].to_numpy(), np.column_stack([xc, xc ** 2]), S1.iso3)
    rows["quadratic"] = {"slope": float(bq[2]), "se": float(seq[2]), "linear": float(bq[1]),
                         "linear_se": float(seq[1]), "n_localities": int(len(S1)),
                         "n_countries": int(S1.iso3.nunique()), "x_centre": float(S1.lpop_ghsl.mean())}
    if M == "P_speed":
        qs = sj["quadratic"]
        check(f"{M} quadratic term", float(bq[2]), qs["quad"], 1e-8, C.label(SJSON[M]))
    for key, lab in (("iv_ghsl_by_map", "IV: lpop_ghsl instrumented by lpop_map"),
                     ("iv_map_by_ghsl", "IV: lpop_map instrumented by lpop_ghsl")):
        s = st[st.row == lab].iloc[0]
        rows[key] = {"slope": float(s.slope), "lo": float(s.lo), "hi": float(s.hi),
                     "n_localities": int(s.n_localities), "n_countries": int(s.n_countries),
                     "first_stage_F_iid": float(s.first_stage_F_iid), "sensitivity_only": True,
                     "source": C.label(STORED[M])}
    for key, r_ in rows.items():
        r_ = dict(r_)
        if "se" in r_ and r_.get("se") is not None:
            r_.update(conv(r_["slope"], r_["se"], mean, sp))
        else:
            r_.update(conv_ci(r_["slope"], r_["lo"], r_["hi"], mean, sp))
        r_ = {k: v for k, v in r_.items() if not isinstance(v, (dict, list))}
        add_shares(r_, key, M, mean, sp)
        rows[key] = r_
    rob[M] = {"mean": mean, "rows": rows}
res["robustness"] = rob
res["classic_max_pop"] = CLASSIC_MAX_POP

# ============================================================================== controls (ed5)
K = pd.read_csv(C.SP["companion"], dtype={"track": str, "segment": str})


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
    C.set_globals(real=sp)
    Xm = X[M].copy()
    mean = float(Xm.y.mean())
    rows = {}
    if M != "sf_v2_footpath":
        Xk = Xm.merge(K, on=["segment", "track"], how="left")
        Xk = Xk[Xk.frames > 0]
        if not sp:
            Xk = Xk[Xk.ids == "joined"]
        dur = "duration_s" if sp else "dur_s"
        stc = pd.read_csv(C.SP["controls"]) if sp else pd.read_csv(INPUTS / f"city_size/controls_{M}.csv")
        for rule in ("primary", "strict", "loose"):
            b, se, n, nv, G_ = NS["within_video"](Xk, f"comp_{rule}", "video")
            rows[f"companion_{rule}"] = {"b": b, "se": se, "n": n, "videos": nv}
            s = stc[(stc.control == f"6b companion ({rule}) vs not, video FE, all P") & (stc.cluster == "video")]
            check(f"{M} companion {rule}", b, float(s.iloc[0].b), 5e-6, C.SP_SRC["controls"] if sp
                  else f"inputs/city_size/controls_{M}.csv")
        Xa = Xk[(Xk.comp_primary == 1) | (Xk.any_near_loose == 0)]
        b, se, n, nv, G_ = NS["within_video"](Xa, "comp_primary", "video")
        rows["companion_vs_alone"] = {"b": b, "se": se, "n": n, "videos": nv}
        b0, se0, *_ = NS["within_video"](Xk, "comp_primary", "video")
        b, se, n, nv, G_ = within_video_ctrl(Xk, "comp_primary", ["median_height", dur])
        rows["companion_held"] = {"b": b, "se": se, "n": n, "videos": nv, "held": ["median box height", "duration"]}
        res.setdefault("companion_share", {})[M] = {r_: float(Xk[f"comp_{r_}"].mean()) for r_ in ("primary", "strict",
                                                                                                  "loose")}
    Xm["lcrowd"] = np.log10(Xm.persons_per_min.where(Xm.persons_per_min > 0))
    b, se, n, nv, G_ = NS["within_video"](Xm, "lcrowd", "video")
    rows["crowding_video"] = {"b": b, "se": se, "n": n, "videos": nv}
    b, se, n, nv, G_ = NS["within_video"](Xm, "lcrowd", "video", fe="loc")
    rows["crowding_locality"] = {"b": b, "se": se, "n": n, "videos": nv}
    check(f"{M} crowding video FE (vs main_results.py)", rows["crowding_video"]["b"],
          R[M]["controls"]["crowding_video_fe"]["b"], 1e-12, "results_main.json")
    for k_, r_ in rows.items():      # crowding: between segments (= contexts); companion: within segment
        r_.update(conv(r_["b"], r_["se"], mean, sp, "between" if k_.startswith("crowding") else "within"))
        r_["p_one_sided"] = float(NS["stats"].norm.cdf(r_["b"] / r_["se"]))
    q = json.load(open(SJSON[M]))["after_plan_crowding"]["quintiles_within_locality"]
    rows["crowding_quintiles"] = {"values": q, "pct": [100 * v / mean / (KB if sp else 1) for v in q]}
    ctl[M] = {"mean": mean, "rows": rows}
res["controls"] = ctl
res["waymo_companion"] = json.load(open(INPUTS / "lidar/waymo_companion.json"))

# ============================================================================== wealth (ed6) and field (ed7)
wr = pd.read_csv(C.SP["wealth_rows"])
WM = {"P_speed": "speed P", "sf_v2_crossers": "v2 crossers", "sf_v2_footpath": "v2 footpath"}
WROWS = [("alone", "1 alone"), ("stature", "3 + national mean height"), ("valid_share", "4 + valid/reliable share"),
         ("crowding", "5 + log10 crowding"), ("latitude", "7 + |latitude| (climate stand-in)"),
         ("all", "9 all of 2a, 3-7")]
res["wealth_ed"] = {M: {**{k: {c: (None if pd.isna(v) else float(v)) for c,
                               v in wr[(wr.measure == WM[M]) & (wr.row == lab)].iloc[0][["n", "countries", "pct",
                                                                                         "pct_lo", "pct_hi"]].items()}
                           for k, lab in WROWS},
                        "spearman_country": float(wr[(wr.measure == WM[M]) &
                                                     (wr.row == "10 country means, unweighted")].iloc[0].spearman),
                        "n_countries_spearman": int(wr[(wr.measure == WM[M]) &
                                                       (wr.row == "10 country means, unweighted")].iloc[0].n)}
                    for M in MEAS}
# crossing speed in real units (common-shift constant; computed once in main_results.py, key "wealth")
for k, lab in WROWS:
    w_ = R["wealth"][f"speed P|{lab}"]
    res["wealth_ed"]["P_speed"][k].update({q: w_[q] for q in ("real_pct", "real_pct_lo", "real_pct_hi", "constant")})
    check(f"wealth ED speed {k}: real x constant = as estimated", w_["real_pct"] * KB,
          res["wealth_ed"]["P_speed"][k]["pct"], 1e-9, C.SP_SRC["wealth_rows"])
f5 = json.load(open(C.SP["field_test"]))
res["field"] = {"P_speed": {**f5["P_speed"], "source": C.SP_SRC["field_test"]}}
for M, f in (("sf_v2_crossers", "wiseman_sf_v2_crossers.json"), ("sf_v2_footpath", "wiseman_sf_v2_footpath.json")):
    j = json.load(open(INPUTS / "field" / f))["Wiseman 2006"]
    res["field"][M] = {**j, "source": f"inputs/field/{f}"}
res["field"]["n_wiseman"] = f5["n_field"]
# Levine and Norenzayan 1999 (31 countries) and the pooled Wiseman + Levine test (within-study ranks), run by
# upstream/field_speeds/levine.py (the matching file was written before the first join).
# Its Wiseman rows must equal the ones above (RNG re-seeded per test).
for M in ("P_speed", "sf_v2_crossers", "sf_v2_footpath"):
    f3 = C.SP["field3"] if M == "P_speed" else INPUTS / f"field/levine_{M}.json"
    j = json.load(open(f3))
    src = C.label(f3)
    for q in ("rho", "p_one_sided_positive"):
        check(f"field {M}: Wiseman {q} in the Levine run = build", j["Wiseman 2006"][q], res["field"][M][q], 1e-12,
              src)
    for i in (0, 1):
        check(f"field {M}: Wiseman CI[{i}] in the Levine run = build", j["Wiseman 2006"]["ci95"][i],
              res["field"][M]["ci95"][i], 1e-12, src)
    res["field"][M]["levine"] = {**j["Levine 1999"], "source": src}
    res["field"][M]["pooled"] = {**j["pooled_within_study_ranks"], "source": src}
    if M == "P_speed":
        res["field"]["levine_internal"] = {k: j[k] for k in j if k.startswith("levine_")} | {"source": src}
res["field"]["n_levine"] = int(json.load(open(C.SP["field3"]))["studies"]["Levine 1999"])

# ============================================================================== ed1: region and income group
wb = pd.read_csv(INPUTS / "economy/world_bank_gdp_per_head_2005_2024.csv")
wb = wb[(wb.indicator == "NY.GDP.PCAP.CD") & (wb.year <= 2023)].dropna(subset=["value"]).sort_values("year").groupby(
    "iso3").last()


def income(v):
    if pd.isna(v):
        return "Not classified"
    return "Low" if v <= 1145 else "Lower-middle" if v <= 4515 else "Upper-middle" if v <= 14005 else "High"


loc = info.reindex(ids983)[["locality", "country", "iso3", "continent", "lat", "lon", "ucdb_pop",
                            "population_locality", "lpop_ghsl"]].copy()
loc["income_standin"] = loc.iso3.map(wb.value).map(income)
# the official World Bank classification for FY2025 (2023 GNI per head, Atlas method), CLASS.xlsx converted
# to csv by upstream/population_income/income_groups.py; Venezuela is unclassified there.
WBC = pd.read_csv(INPUTS / "economy/world_bank_income_groups.csv", keep_default_na=False)
WBC = WBC[WBC.Code.str.len() == 3].set_index("Code")["Income group"]
GRP = {"Low income": "Low", "Lower middle income": "Lower-middle", "Upper middle income": "Upper-middle",
       "High income": "High"}
loc["income"] = loc.iso3.map(WBC).map(GRP).fillna("Not classified")
for M in MEAS:
    loc[f"tracks_{M}"] = ALL[M].n.reindex(loc.index).fillna(0).astype(int)
    loc[f"in50_{M}"] = loc.index.isin(L50[M].index)
loc.index.name = "id"
loc.to_csv(OUT / "data" / "sample_localities.csv")
check("localities with any speed track (all in the 983)", int((loc.tracks_P_speed > 0).sum()),
      int(ALL["P_speed"].index.isin(ids983).sum()), 0, C.SP_SRC["table"])
ed1 = {}
for dim in ("continent", "income"):
    out = []
    for gname, g in loc.groupby(dim):
        r_ = {"group": gname, "localities": int(len(g)), "countries": int(g.iso3.nunique())}
        for M in MEAS:
            r_[f"loc50_{M}"] = int(g[f"in50_{M}"].sum())
            r_[f"tracks_{M}"] = int(g[f"tracks_{M}"].sum())
        out.append(r_)
    ed1[dim] = out
res["ed1"] = ed1
res["income_rule"] = ("World Bank country classification by income, FY2025 (2023 GNI per head, Atlas method; "
                      "CLASS.xlsx)")
res["income_unclassified_countries"] = sorted(loc[loc.income == "Not classified"].iso3.unique().tolist())
_dif = loc[loc.income != loc.income_standin]
res["income_vs_standin"] = {"localities_differing": int(len(_dif)), "countries_differing": int(_dif.iso3.nunique()),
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

# ============================================================================== panel n for figure captions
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

# ============================================================================== individual against locality variation
# Lidar walking speed of the calibration's tracks (Waymo out-of-sample 193 + Argoverse 2 primary window 30): SD between
# pedestrians, pooled and within recording (log), with a bootstrap over recordings and logs within each dataset (the
# calibration's count). Set beside the SD of locality means in real units (common-shift constant): observed, and net
# of sampling noise. Sensitivity of Fig. 4b (crossing speed): the between-segment components (video, locality, country)
# scaled by (AD / common-shift constant)^2 against the track component; measurement-error share of single estimates
# on the lidar tracks.
WMd = pd.read_csv(OUT / "data" / "waymo_model.csv").rename(columns={"source_id": "rec"}).assign(ds="waymo")
AMd = pd.read_csv(OUT / "data" / "av2_model.csv").rename(columns={"log": "rec"}).assign(ds="av2")
LD = pd.concat([WMd[["ds", "rec", "lidar", "model"]], AMd[["ds", "rec", "lidar", "model"]]], ignore_index=True)
LD["g"] = LD.ds + "|" + LD.rec
assert len(LD) == C.CAL["n_tracks"]
NB = int(re.search(r"bootstrap \(([\d,]+)\)", C.CAL["definition"]).group(1).replace(",", ""))


def lidar_stats(d):
    dev = d.lidar - d.groupby("g").lidar.transform("mean")      # g: recording/log (a fresh id per bootstrap copy)
    k = d.g.nunique()
    r = np.corrcoef(d.lidar, d.model)[0, 1]
    e_ad = d.model - AD * d.lidar
    return {"sd_pooled": float(d.lidar.std(ddof=1)), "sd_within": float(np.sqrt((dev ** 2).sum() / (len(d) - k))),
            "err_share_r2": float(1 - r ** 2),                    # residual of the OLS line of estimate on lidar speed
            "err_share_ad": float(e_ad.var(ddof=1) / d.model.var(ddof=1)),   # estimate - AD x lidar (AD fixed)
            "var_err_r2": float((1 - r ** 2) * d.model.var(ddof=1)), "var_model": float(d.model.var(ddof=1))}


rng_l = np.random.default_rng(20261229)
groups = {ds: [g for _, g in LD[LD.ds == ds].groupby("rec")] for ds in ("waymo", "av2")}
boot = []
for _ in range(NB):
    parts = [groups[ds][i] for ds in groups for i in rng_l.integers(0, len(groups[ds]), len(groups[ds]))]
    boot.append(lidar_stats(pd.concat([p_.assign(g=j) for j, p_ in enumerate(parts)], ignore_index=True)))
boot = pd.DataFrame(boot)
li = {k: {"value": v, "ci95": [float(boot[k].quantile(.025)), float(boot[k].quantile(.975))]} for k,
      v in lidar_stats(LD).items()}
li["n"] = int(len(LD))
li["recordings"] = int(LD.groupby(["ds", "rec"]).ngroups)
li["recordings_multi"] = int((LD.groupby(["ds", "rec"]).size() > 1).sum())
li["bootstrap"] = NB
rel = R["P_speed"]["reliability"]
g_mean = float(L50["P_speed"]["mean"].mean())
sd_loc_obs = float(L50["P_speed"]["mean"].std()) / KB
sd_loc_true = rel["true_sd_of_means"] / KB
check("SD of locality means / common-shift constant (vs main_results.py sdSpeedReal)", sd_loc_obs,
      R["P_speed"]["real_sd_of_means"], 1e-9, "results_main.json")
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
li["fig4b_sensitivity"] = {"factor": f2, "shares_scaled": sc, "shares_as_estimated": vs,
                           "moves_pp": {k: 100 * (sc[k] - vs[k]) for k in sc},
                           "max_move_pp": float(max(abs(100 * (sc[k] - vs[k])) for k in sc)),
                           "var_track_as_estimated": var_track_abs, "var_total_as_estimated": vt,
                           "lidar_var_err_over_crowd_track_var": li["var_err_r2"]["value"] / var_track_abs}
res["individual_vs_locality"] = li
json.dump(res, open(OUT / "results_robustness.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item")
          else str(o))
old = pd.read_csv(OUT / "reproduction.csv")
old = old[~old.quantity.isin([r["quantity"] for r in repro])]
Rp = pd.concat([old, pd.DataFrame(repro)], ignore_index=True)
Rp.to_csv(OUT / "reproduction.csv", index=False, float_format="%.8g")
new = pd.DataFrame(repro)
print(new[~new.ok].to_string() if (~new.ok).any() else f"all {len(new)} new checks pass; {len(Rp)} in all, failing "
      f"{int((~Rp.ok).sum())}")

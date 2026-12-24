"""Footpath walkers against lidar, the exact hold-out of the lidar validation, and like-with-like rows of the city-size
relation (busy streets, footpath walkers alone by day, functional urban areas), with the conversion constant by
city-size class and the share of valid readings by city size.

Definitions (protocol written before the results; all rows exploratory, added after the main results):
- Footpath walkers against lidar (lidar/footpath_lidar.csv, from tools/full_run/lidar/footpath_walkers.py): camera
  person tracks of >= 3 s on Waymo and Argoverse 2 that the production box rule does not count as crossing, matched to
  a lidar track by the strict association of the speed validation; lidar speed = mean over the camera track's span;
  step frequency and its validity as in production. Crossers = the step-frequency validation set (Waymo and
  Argoverse 2 crossers with a valid reading). Rank correlation on all valid readings; logarithmic quantities on lidar
  speeds of 0.10-3.50 m/s. Between-person elasticity = 1 / slope of ln f on ln v (as for crossers). Between-group
  elasticity = slope of the recording mean of ln v on the recording mean of ln f, weighted by the number of walkers,
  recordings with >= 3 walkers. 95 % CIs from 2,000 bootstrap resamples of recordings within each dataset.
- Hold-out: development = Waymo training recordings (cross-validated estimates), waymo_validation = recordings held out
  until the speed model was frozen, argoverse2 = never used in a fit; the last two are the tracks never used in any fit
  or selection. All enter the pooled conversion constant. Step frequency v2 was chosen on the Waymo crossers.
- Like-with-like rows: rows, locality threshold (50 tracks) and shares of the classic relation as in the city-size
  table (main_results.py). Busy streets: tracks of segments in the top third of persons per minute among the segments
  that contribute tracks of the measure. Footpath walkers alone by day: valid footpath step frequencies with nobody
  near them (loose companion rule, joined track ids) in daytime segments. Functional urban areas: log10 2015
  population of the GHS-FUA polygon that contains the locality (localities/fua_match.csv.gz).
"""
import re

import numpy as np
import pandas as pd
from scipy import stats

from utils.city_size.measures import MEASURES
from utils.city_size.regression import CLASSIC, SlopeModel, ols_cluster
from utils.city_size.sources import save_json
from utils.lidar.conversion import lognormal
from utils.lidar.pedestrians import average_derivative, exponents
from utils.lidar.settings import SPEED_BINS

SEED_LIDAR, SEED_ROWS, SEED_HOLDOUT = 20261231, 20270101, 20270102
BOOTSTRAP = 2000
LIDAR_RANGE = (0.10, 3.50)          # lidar speeds used where a logarithm is taken (validation population's range)
GROUP_MINIMUM = 3                   # walkers per recording in the between-group elasticity
MINIMUM_TRACKS = 50
UNDERPOWERED = 100                  # fewer valid footpath walkers pooled: no conclusion
RHO_FLOOR = 0.2                     # lower limit above which step frequency tracks walking speed
SECONDARY_SPEED = 0.5               # secondary set of the crosser / footpath contrast: lidar speed >= 0.5 m/s
SPECS = [("pooled_ghsl", "lpop_ghsl", (), False), ("pooled_map", "lpop_map", (), False),
         ("within_ghsl", "lpop_ghsl", (), True), ("within_map", "lpop_map", (), True),
         ("gdp_ghsl", "lpop_ghsl", ("lppp",), False), ("gdp_map", "lpop_map", ("lppp",), False)]
FUA_SPECS = [("pooled_fua", "lpop_fua", (), False), ("within_fua", "lpop_fua", (), True),
             ("gdp_fua", "lpop_fua", ("lppp",), False)]
FUA = "localities/fua_match.csv.gz"


def _interval(draws):
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def _resampler(d, rng):
    """Index arrays of bootstrap resamples of recordings within each dataset; each drawn recording is a new cluster."""
    keys = d.dataset.astype(str) + "|" + d.recording.astype(str)
    groups = {ds: [np.flatnonzero(keys.to_numpy() == k) for k in pd.unique(keys[d.dataset == ds])]
              for ds in pd.unique(d.dataset)}
    for _ in range(BOOTSTRAP):
        parts, cluster = [], []
        for members in groups.values():
            for i in rng.integers(0, len(members), len(members)):
                parts.append(members[i])
                cluster.append(np.full(len(members[i]), len(cluster)))
        yield np.concatenate(parts), np.concatenate(cluster)


def _weighted_slope(x, y, w):
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    return float(((x - xm) * (y - ym) * w).sum() / (((x - xm) ** 2) * w).sum())


def _footpath_statistics(d):
    """The outcomes of the footpath comparison on one (resampled) table; column g is the recording cluster."""
    valid = d[(d.valid_sf == 1) & d.lidar.notna()]
    foot, cross = valid[valid.group == "footpath"], valid[valid.group == "crosser_validation"]
    in_range = valid[valid.lidar.between(*LIDAR_RANGE)]
    foot_r, cross_r = in_range[in_range.group == "footpath"], in_range[in_range.group == "crosser_validation"]
    out = {"rho_pooled": stats.spearmanr(foot.lidar, foot.step_frequency)[0]}
    for ds in ("waymo", "av2"):
        f = foot[foot.dataset == ds]
        out[f"rho_{ds}"] = stats.spearmanr(f.lidar, f.step_frequency)[0] if len(f) > 2 else np.nan
    plain = foot[foot.gt_crossing != 1]
    out["rho_pooled_not_lidar_crossing"] = stats.spearmanr(plain.lidar, plain.step_frequency)[0]
    e = exponents(foot_r.rename(columns={"lidar": "ref", "step_frequency": "cad"}))
    out["eps_between_person"], out["slope_lnf_on_lnv"] = e[0], e[2]
    g = foot_r.assign(lv=np.log(foot_r.lidar), lf=np.log(foot_r.step_frequency)).groupby("g").agg(
        lv=("lv", "mean"), lf=("lf", "mean"), n=("lv", "size"))
    g = g[g.n >= GROUP_MINIMUM]
    out["eps_between_group"] = _weighted_slope(g.lf.to_numpy(), g.lv.to_numpy(), g.n.to_numpy()) if len(g) > 2 \
        else np.nan
    out["mean_ratio"] = cross.lidar.mean() / foot.lidar.mean()
    out["sd_log_ratio"] = np.log(cross_r.lidar).std(ddof=1) / np.log(foot_r.lidar).std(ddof=1)
    fast = d[d.lidar >= SECONDARY_SPEED]
    fc, ff = fast[fast.group == "crosser_validation"], fast[fast.group == "footpath"]
    out["mean_ratio_secondary"] = fc.lidar.mean() / ff.lidar.mean()
    out["sd_log_ratio_secondary"] = np.log(fc.lidar).std(ddof=1) / np.log(ff.lidar).std(ddof=1)
    return out


def footpath_lidar(src):
    """Outcomes 1-4 of the footpath comparison, with counts and the decision rules."""
    t = src.csv("lidar/footpath_lidar.csv")
    t = t[t.group.isin(["footpath", "crosser_validation"])].reset_index(drop=True)
    t["g"] = t.dataset + "|" + t.recording.astype(str)
    point = _footpath_statistics(t)
    rng = np.random.default_rng(SEED_LIDAR)
    draws = []
    for index, cluster in _resampler(t, rng):
        draws.append(_footpath_statistics(t.iloc[index].assign(g=cluster)))
    draws = pd.DataFrame(draws)
    out = {k: {"value": float(v), "ci95": _interval(draws[k])} for k, v in point.items()}
    valid = t[(t.valid_sf == 1) & t.lidar.notna()]
    foot = valid[valid.group == "footpath"]
    in_range = foot[foot.lidar.between(*LIDAR_RANGE)]
    groups = in_range.groupby("g").size()
    counts = {"footpath_valid": len(foot), "footpath_valid_waymo": int((foot.dataset == "waymo").sum()),
              "footpath_valid_av2": int((foot.dataset == "av2").sum()),
              "footpath_recordings": int(foot.g.nunique()), "footpath_in_range": len(in_range),
              "footpath_out_of_range": len(foot) - len(in_range),
              "footpath_lidar_crossing": int((foot.gt_crossing == 1).sum()),
              "group_recordings": int((groups >= GROUP_MINIMUM).sum()),
              "group_walkers": int(groups[groups >= GROUP_MINIMUM].sum()),
              "crossers_valid": int((valid.group == "crosser_validation").sum()),
              "footpath_matched": int((t.group == "footpath").sum()),
              "secondary_crossers": int(((t.group == "crosser_validation") & (t.lidar >= SECONDARY_SPEED)).sum()),
              "secondary_footpath": int(((t.group == "footpath") & (t.lidar >= SECONDARY_SPEED)).sum()),
              "mean_lidar_footpath": float(foot.lidar.mean()),
              "mean_lidar_crossers": float(valid[valid.group == "crosser_validation"].lidar.mean())}
    out["counts"] = counts
    eps = out["eps_between_group"]["ci95"]
    out["decisions"] = {
        "underpowered": counts["footpath_valid"] < UNDERPOWERED,
        "tracks_walking_speed": out["rho_pooled"]["ci95"][0] > RHO_FLOOR,
        "crossing_compresses": out["sd_log_ratio"]["ci95"][1] < 1,
        "group_elasticity_outside_2p17_3p40": eps[1] < 2.17 or eps[0] > 3.40}
    return out


def holdout(src, cal, check):
    """n, r, average derivative and mean error of the speed estimate by split; step frequency off the choice set."""
    speed = pd.concat([src.csv(f"lidar/speed_{d}.csv", float_precision="round_trip").assign(dataset=d)
                       for d in ("waymo", "av2")], ignore_index=True)
    check("pedestrians with lidar speed in the split table", len(speed), cal["by_dataset"]["pooled"]["n_tracks"], 0,
          "results/full_run/lidar/av2_tests.json")
    subsets = {"development": speed.split == "development", "waymo_validation": speed.split == "waymo_validation",
               "argoverse2": speed.split == "argoverse2", "never_used": speed.split != "development",
               "all": speed.split.notna()}

    def stats_of(d):
        return {"r": float(np.corrcoef(d.lidar, d.model)[0, 1]),
                "ad": average_derivative(d.lidar.to_numpy(), d.model.to_numpy()),
                "mean_error": float((d.model - d.lidar).mean()), "mae": float((d.model - d.lidar).abs().mean()),
                "ols_slope": float(np.polyfit(d.lidar, d.model, 1)[0])}

    out, rng = {}, np.random.default_rng(SEED_HOLDOUT)
    for name, mask in subsets.items():
        d = speed[mask].reset_index(drop=True)
        point = stats_of(d)
        draws = pd.DataFrame([stats_of(d.iloc[i]) for i, _ in _resampler(d, rng)])
        out[name] = {"n": len(d), "recordings": int(d.groupby(["dataset", "recording"]).ngroups),
                     **{k: {"value": v, "ci95": _interval(draws[k])} for k, v in point.items()}}
    check("hold-out: average derivative of all tracks = pooled calibration", out["all"]["ad"]["value"],
          cal["by_dataset"]["pooled"]["average_derivative"], 1e-9, "results/full_run/lidar/av2_tests.json")
    sf = pd.concat([src.csv(f"lidar/step_frequency_{d}.csv").assign(dataset=d) for d in ("waymo", "av2")],
                   ignore_index=True)
    used = sf.dataset == "waymo"
    out["step_frequency"] = {"choice_tracks_valid": int(used.sum()),
                             "choice_tracks_valid_development": int((sf.split == "development").sum()),
                             "choice_tracks_valid_waymo_validation": int((sf.split == "waymo_validation").sum()),
                             "choice_rho": float(stats.spearmanr(sf.lidar[used], sf.step_frequency[used])[0])}
    d = sf[~used].reset_index(drop=True)
    point = stats.spearmanr(d.lidar, d.step_frequency)[0]
    draws = [stats.spearmanr(d.lidar.iloc[i], d.step_frequency.iloc[i])[0] for i, _ in _resampler(d, rng)]
    out["step_frequency"]["not_used_av2_crossers"] = {"n": len(d), "rho": float(point), "ci95": _interval(draws)}
    return out


class _Rows:
    """Rows of the city-size table and their shares of the classic relation, as in main_results.py."""

    def __init__(self, data, R, lidar):
        self.data, self.classic_beta = data, R["classic_beta_at_mean"]
        self.kb, self.kbd = data.constants["between"][0], data.draws("between", 20261215)
        self.eps_lit, self.eps_lidar = R["literature"]["eps_lit"], R["lidar_elasticity"]["eps_reverse"]
        self.eps_draws = lidar["elasticity_draws"]
        self.nd = len(self.kbd)
        self.rng = np.random.default_rng(SEED_ROWS)

    def rows(self, L, specs, speed):
        out = {}
        model = self.data.model(real=speed)
        for key, x, covs, fe in specs:
            d = (L.dropna(subset=["lppp"]) if covs else L).dropna(subset=["mean", x, *covs])
            if len(d) < 5 or d.iso3.nunique() < 3:
                continue
            r = model.row(key, d, x, covs=covs, fe=fe)
            vbar = d["mean"].mean()
            r.update(mean=vbar, n_tracks=int(d.n.sum()))
            ln10 = np.log(10)
            if speed:
                dr = self.rng.normal(r["slope"], r["se"], self.nd) / self.kbd / (vbar * ln10)
                r["share"] = r["slope"] / self.kb / (vbar * ln10) / self.classic_beta
                r["share_lo"], r["share_hi"] = _interval(dr / self.classic_beta)
            else:
                y = np.log10(d["mean"].to_numpy())
                Xm = d[[x, *covs]].to_numpy(float)
                if fe:
                    Xm = np.column_stack([Xm, pd.get_dummies(d.iso3, drop_first=True, dtype=float).to_numpy()])
                b, se, _ = ols_cluster(y, Xm, d.iso3)
                r["beta"], r["beta_se"] = float(b[1]), float(se[1])
                bdraw = self.rng.normal(b[1], se[1], self.nd)
                elasticities = (("lit", self.eps_lit, self.eps_lit), ("lidar", self.eps_lidar, self.eps_draws))
                for tag, eps, draws in elasticities:
                    r[f"share_{tag}"] = float(b[1]) * eps / self.classic_beta
                    r[f"share_{tag}_lo"], r[f"share_{tag}_hi"] = _interval(bdraw * draws / self.classic_beta)
            tags = ("",) if speed else ("_lit", "_lidar")
            r["excludes_classic"] = all(r[f"share{t}_hi"] < 1 for t in tags)
            r["below_half"] = all(r[f"share{t}_hi"] < 0.5 for t in tags)
            out[key] = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        return out


def _nested(text):
    """Lists of whole numbers per video from a mapping cell such as "[[0,1],[0]]"."""
    return [[int(float(y)) for y in g.split(",") if y.strip()] for g in re.findall(r"\[([^\]]*)\]", str(text)[1:-1])]


def _night(mapping):
    """Time of day of each segment (0 day, 1 night), keyed video_start, as in robustness.py."""
    night = {}
    for r in mapping.itertuples():
        tods, starts = (_nested(text) for text in (r.time_of_day, r.start_time))
        for i, video in enumerate(x for x in str(r.videos).strip("[]").split(",") if x != ""):
            for a, t_ in zip(starts[i] if i < len(starts) else [], tods[i] if i < len(tods) else []):
                night[f"{video}_{a}"] = t_
    return night


def like_with_like(src, data, R, lidar, check):
    rows = _Rows(data, R, lidar)
    crowd = src.csv("crossings/segment_persons_per_min.csv.gz").set_index("segment").persons_per_min
    out = {"busy": {}, "alone_day": {}, "fua": {}}
    for M in MEASURES:
        speed = M == "P_speed"
        X = data.load(M)
        if speed:
            same = X.persons_per_min.notna()
            check(f"{M}: persons per minute of the segment table = that of the crossing table",
                  float((X.segment.map(crowd)[same] - X.persons_per_min[same]).abs().max()), 0.0, 1e-4,
                  src.label("crossings/segment_persons_per_min.csv.gz"))
        X = X.assign(ppm=X.segment.map(crowd))
        segments = X.drop_duplicates("segment").ppm.dropna()
        threshold = float(segments.quantile(2 / 3))
        busy = X[X.ppm >= threshold]
        L = data.loc_table(busy, MINIMUM_TRACKS)
        out["busy"][M] = {"threshold_persons_per_min": threshold, "segments": int(len(segments)),
                          "segments_without_value": int(X.drop_duplicates("segment").ppm.isna().sum()),
                          "tracks": int(len(busy)), "rows": rows.rows(L, SPECS, speed)}
    X = data.load("sf_v2_footpath")
    companions = src.csv("crossings/footpath_companions.csv.gz", dtype={"track": str, "segment": str})
    night = _night(data.mapping)
    X = X.assign(night=X.segment.str.rsplit("_", n=1).str[0].map(night))
    X = X.merge(companions, on=["segment", "track"], how="left")
    check("footpath tracks with a time of day in the mapping", int(X.night.isna().sum()), 0, 0,
          src.label("localities/mapping.csv.gz"))
    alone = X[(X.frames > 0) & (X.night == 0) & (X.any_near_loose == 0) & (X.ids == "joined")]
    L = data.loc_table(alone, MINIMUM_TRACKS)
    out["alone_day"] = {"tracks_all": int(len(X)), "tracks_with_companion_check": int((X.frames > 0).sum()),
                        "share_alone": float((X[X.frames > 0].any_near_loose == 0).mean()),
                        "share_day": float((X.night == 0).mean()), "tracks": int(len(alone)),
                        "rows": rows.rows(L, SPECS, False)}
    if src.exists(FUA):
        fua = src.csv(FUA).set_index("id")
        info = data.info.join(fua[["fua_pop"]])
        data.info["lpop_fua"] = np.log10(info.fua_pop.where(info.fua_pop > 0))
        out["fua"]["matched_localities"] = int(data.info.lpop_fua.notna().sum())
        for M in MEASURES:
            L = data.loc_table(data.load(M), MINIMUM_TRACKS)
            out["fua"][M] = {"localities_main": int(L.lpop_ghsl.notna().sum()),
                             "localities_matched": int(L.lpop_fua.notna().sum()),
                             "rows": rows.rows(L, FUA_SPECS, M == "P_speed")}
        data.info.drop(columns="lpop_fua", inplace=True)
    return out


def class_constants(src, data):
    """The dashcam common-shift response by city-size class with its interval, and the conversion constant it implies
    (the pooled common-shift constant scaled by the class response over the pooled response)."""
    t = src.csv("lidar/dashcam_response_by_class.csv")
    cc = src.json("lidar/conversion_constants.json")["dashcam"]
    kb = data.constants["between"][0]
    out = {}
    for r in t.itertuples():
        out[r.level] = {"E_common": float(r.E_common), "lo": float(r.E_common_lo), "hi": float(r.E_common_hi),
                        "localities": int(r.localities), "n": int(r.n),
                        "constant": kb * r.E_common / cc["E_common"],
                        "constant_lo": kb * r.E_common_lo / cc["E_common"],
                        "constant_hi": kb * r.E_common_hi / cc["E_common"],
                        "stored_point": float(cc["E_common_by_class"][r.level])}
    return out


def valid_shares(src, data):
    """Slope of the per-locality share of valid readings on log10 urban-centre population (OLS, CI by country)."""
    seg_loc = src.csv("step_frequency/segment_stats_v2.csv.gz")
    loc = seg_loc.drop_duplicates("stem").set_index("stem")["loc"]
    picks = src.csv("crossings/picks.csv.gz", usecols=["segment", "valid"])
    picks["loc"] = picks.segment.map(loc)
    picks["hours"] = picks.segment.str.rsplit("_", n=2).str[0].map(data.hours)
    picks = picks[~(picks.hours > 4.5) & picks["loc"].notna()]
    shares = {"speed": picks.groupby("loc").agg(k=("valid", "sum"), n=("valid", "size"))}
    seg_loc["hours"] = seg_loc.stem.str.rsplit("_", n=2).str[0].map(data.hours)
    seg_loc = seg_loc[~(seg_loc.hours > 4.5)]
    for measure, tag in (("crossers", "sf_crossers"), ("other", "sf_footpath")):
        s = seg_loc[seg_loc.measure == measure]
        shares[tag] = s.groupby("loc").agg(k=("n_valid", "sum"), n=("n_all", "sum"))
    out = {}
    for tag, s in shares.items():
        s = s[s.n >= MINIMUM_TRACKS].copy()
        s.index = s.index.astype(int)
        s = s.join(data.info[["lpop_ghsl", "iso3"]]).dropna(subset=["lpop_ghsl"])
        y = 100 * s.k / s.n
        b, se, _ = ols_cluster(y.to_numpy(), s[["lpop_ghsl"]].to_numpy(float), s.iso3)
        out[tag] = {"slope_pp": float(b[1]), "lo": float(b[1] - 1.96 * se[1]), "hi": float(b[1] + 1.96 * se[1]),
                    "mean_share": float(y.mean()), "localities": int(len(s)), "countries": int(s.iso3.nunique())}
    return out


# ======================================================== evidence batch 2 (exploratory; defined after batch 1)
SEED_RESPONSE, SEED_CONVERSION, SEED_BUSY = 20270103, 20270104, 20270105
ORDINARY = (0.8, 2.0)                # ordinary walking speeds (m/s)
SPEED_BIN_EDGES = [0.0, 0.5, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, np.inf]
SPEED_BIN_NAMES = ["0-0.5", "0.5-0.8", "0.8-1.0", "1.0-1.2", "1.2-1.4", "1.4-1.6", "1.6-2.0", ">2.0"]
CLASSIC_RATIO = 1.197                # the classic relation: speed x 1.197 per tenfold population
GROUPS = {"foot": "footpath", "cross": "crosser_validation"}


def _isotonic_response(lv, lf):
    """Common-shift response R of ln f to ln v: mean over walkers of [m(ln v + ln 1.197) - m(ln v)] / ln 1.197, m the
    increasing isotonic regression of ln f on ln v (pool-adjacent-violators), constant beyond the observed range."""
    from sklearn.isotonic import IsotonicRegression
    m = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(lv, lf)
    shift = np.log(CLASSIC_RATIO)
    return float(np.mean((m.predict(lv + shift) - m.predict(lv)) / shift))


def _response_statistics(d):
    """Slopes of ln f on ln v (all speeds 0.10-3.50 m/s; ordinary walking), isotonic response and binned average
    derivative per group, on one (resampled) table. Selecting tracks on the regressor (lidar speed) leaves the
    least-squares slope within the selected range unbiased."""
    v = d[(d.valid_sf == 1) & d.lidar.between(*LIDAR_RANGE)]
    out = {}
    for tag, group in GROUPS.items():
        x = v[v.group == group]
        lv, lf = np.log(x.lidar.to_numpy()), np.log(x.step_frequency.to_numpy())
        ordinary = x.lidar.between(*ORDINARY).to_numpy()
        out[f"{tag}_slope_all"] = float(np.polyfit(lv, lf, 1)[0])
        out[f"{tag}_slope_ordinary"] = float(np.polyfit(lv[ordinary], lf[ordinary], 1)[0])
        out[f"{tag}_eps_all"] = 1 / out[f"{tag}_slope_all"]
        out[f"{tag}_eps_ordinary"] = 1 / out[f"{tag}_slope_ordinary"]
        out[f"{tag}_R"] = _isotonic_response(lv, lf)
        out[f"{tag}_eps_isotonic"] = 1 / out[f"{tag}_R"] if out[f"{tag}_R"] > 0 else np.nan
        out[f"{tag}_ad_log"] = average_derivative(lv, lf, edges=np.log(SPEED_BINS))
    out["diff_slope_ordinary"] = out["foot_slope_ordinary"] - out["cross_slope_ordinary"]
    return out


def _logit_cluster(y, x, groups):
    """Logistic regression of y on x (Newton steps) with standard errors clustered by group."""
    X = np.column_stack([np.ones(len(y)), x])
    b = np.zeros(2)
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ b))
    Hi = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    scores = pd.DataFrame(X * (y - p)[:, None]).groupby(pd.factorize(pd.Series(groups).to_numpy())[0]).sum()
    G = len(scores)
    V = Hi @ (scores.T.to_numpy() @ scores.to_numpy()) @ Hi * G / (G - 1)
    return float(b[1]), float(np.sqrt(V[1, 1])), G


def step_response(src):
    """Items 1-3 of batch 2: response of step frequency to speed by range, the classic relation in units of step
    frequency (isotonic response), and whether validity selects on speed."""
    t = src.csv("lidar/footpath_lidar.csv")
    t = t[t.group.isin(list(GROUPS.values()))].reset_index(drop=True)
    t["g"] = t.dataset + "|" + t.recording.astype(str)
    point = _response_statistics(t)
    rng = np.random.default_rng(SEED_RESPONSE)
    draws = pd.DataFrame([_response_statistics(t.iloc[i].assign(g=c)) for i, c in _resampler(t, rng)])
    out = {k: {"value": float(v), "ci95": _interval(draws[k])} for k, v in point.items()}
    out["draws"] = {k: draws[k].to_numpy() for k in draws.columns if "_eps_" in k}
    seen = t[t.lidar.notna()].assign(bin=lambda d: pd.cut(d.lidar, SPEED_BIN_EDGES, right=False,
                                                          labels=SPEED_BIN_NAMES))
    bins = {}
    for tag, group in GROUPS.items():
        g = seen[seen.group == group]
        valid = g[g.valid_sf == 1]
        bins[tag] = {name: {"n_matched": int((g.bin == name).sum()), "n_valid": int((valid.bin == name).sum()),
                            "valid_share": float((g[g.bin == name].valid_sf == 1).mean()) if (g.bin == name).any()
                            else np.nan,
                            "mean_step_frequency": float(valid[valid.bin == name].step_frequency.mean())
                            if (valid.bin == name).any() else np.nan} for name in SPEED_BIN_NAMES}
        o = g[g.lidar.between(*ORDINARY)]
        b, se, G = _logit_cluster(o.valid_sf.to_numpy(float), np.log(o.lidar.to_numpy()), o.g)
        out[f"{tag}_validity_logit"] = {"slope": b, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "n": int(len(o)),
                                        "recordings": G}
        out[f"{tag}_n"] = int(((g.valid_sf == 1) & g.lidar.between(*LIDAR_RANGE)).sum())
        out[f"{tag}_n_ordinary"] = int(((g.valid_sf == 1) & g.lidar.between(*ORDINARY)).sum())
    out["bins"] = bins
    return out


def conversions(R, w, response, data):
    """Item 4: shares of the classic relation of the step-frequency rows (city-size table and like-with-like rows)
    under the elasticities of items 1 and 2; footpath rows with footpath values, crossers' rows with crossers' values
    (and, most conservative, the footpath all-speed value for crossers' rows too)."""
    rng = np.random.default_rng(SEED_CONVERSION)
    nd = data.calibration["draws"]
    classic_beta = R["classic_beta_at_mean"]
    sets = {"main": {M: R[M]["rows"] for M in ("sf_v2_crossers", "sf_v2_footpath")},
            "busy": {M: w["busy"][M]["rows"] for M in ("sf_v2_crossers", "sf_v2_footpath")},
            "alone_day": {"sf_v2_footpath": w["alone_day"]["rows"]}}
    if w.get("fua"):
        sets["fua"] = {M: w["fua"][M]["rows"] for M in ("sf_v2_crossers", "sf_v2_footpath")}
    which = {"all_speeds": "eps_all", "all_speeds_footpath_value": "eps_all", "ordinary": "eps_ordinary",
             "isotonic": "eps_isotonic"}
    out = {}
    for conv, key in which.items():
        out[conv] = {"rows": {}}
        for M, tag in (("sf_v2_footpath", "foot"), ("sf_v2_crossers", "cross")):
            source = "foot" if conv == "all_speeds_footpath_value" else tag
            eps = response[f"{source}_{key}"]["value"]
            pool = np.asarray(response["draws"][f"{source}_{key}"], float)
            pool = pool[np.isfinite(pool) & (pool > 0)]
            eps_draws = rng.choice(pool, nd)
            shares = []
            for name, by_measure in sets.items():
                for spec, r in by_measure.get(M, {}).items():
                    if "beta" not in r:
                        continue
                    sh = rng.normal(r["beta"], r["beta_se"], nd) * eps_draws / classic_beta
                    lo, hi = _interval(sh)
                    entry = {"share": r["beta"] * eps / classic_beta, "share_lo": lo, "share_hi": hi}
                    out[conv]["rows"][f"{name}|{M}|{spec}"] = entry
                    shares.append(entry)
            out[conv][tag] = {"elasticity": eps, "min_share": min(e["share"] for e in shares),
                              "max_share": max(e["share"] for e in shares),
                              "max_upper": max(e["share_hi"] for e in shares), "rows": len(shares)}
    return out


def busy_streets(src, data, R, w, check):
    """Item 5: busy-street crossing-speed rows with the absolute speed model, rows by third of persons per minute
    and the slope difference of the top third, and whether busy segments are busier in larger cities."""
    from utils.city_size.absolute_model import CONVERSION, TABLE
    rng = np.random.default_rng(SEED_BUSY)
    crowd = src.csv("crossings/segment_persons_per_min.csv.gz").set_index("segment").persons_per_min
    X = data.load("P_speed")
    X = X.assign(ppm=X.segment.map(crowd))
    threshold = w["busy"]["P_speed"]["threshold_persons_per_min"]
    out = {}
    if src.exists(TABLE) and src.exists(CONVERSION):
        alt = src.csv(TABLE, dtype={"track": str}).set_index(["segment", "track"])
        X["y_absolute"] = alt.speed_absolute.reindex(list(zip(X.segment, X.track.astype(str)))).to_numpy()
        cst = src.json(CONVERSION)["absolute"]["common_shift"]
        model = SlopeModel(True, cst["value"], cst["ci95"], *lognormal(*cst["ci95"]))
        L = data.loc_table(X[X.ppm >= threshold].assign(y=lambda d: d.y_absolute), MINIMUM_TRACKS)
        rows = {}
        for key, x, covs, fe in SPECS:
            d = L.dropna(subset=["lppp"]) if covs else L
            r = model.row(key, d, x, covs=covs, fe=fe)
            r["share"], r["share_lo"], r["share_hi"] = (100 * r[k] / CLASSIC for k in ("real", "real_lo", "real_hi"))
            r["excludes_zero"] = bool(r["real_lo"] > 0 or r["real_hi"] < 0)
            rows[key] = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        n = sum(r["excludes_zero"] for r in rows.values())
        out["absolute"] = {"rows": rows, "rows_excluding_zero": int(n), "robust": bool(n >= 4)}
    segments = X.drop_duplicates("segment").ppm.dropna()
    cuts = [-np.inf, float(segments.quantile(1 / 3)), float(segments.quantile(2 / 3)), np.inf]
    X["third"] = pd.cut(X.ppm, cuts, right=False, labels=["low", "middle", "top"])
    model = data.model(real=True)
    kb, kbd = data.constants["between"][0], data.draws("between", SEED_BUSY)
    out["thirds"] = {"cuts": cuts[1:3], "rows": {}}
    for third in ("low", "middle", "top"):
        L = data.loc_table(X[X.third == third], MINIMUM_TRACKS)
        rows = {}
        for key, x, covs, fe in SPECS:
            d = (L.dropna(subset=["lppp"]) if covs else L).dropna(subset=["mean", x])
            r = model.row(key, d, x, covs=covs, fe=fe)
            r["share"], r["share_lo"], r["share_hi"] = (100 * r[k] / CLASSIC for k in ("real", "real_lo", "real_hi"))
            rows[key] = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        out["thirds"]["rows"][third] = rows
    cells = []
    for top, part in ((1, X[X.third == "top"]), (0, X[X.third.isin(["low", "middle"])])):
        cells.append(data.loc_table(part, MINIMUM_TRACKS).assign(top=top))
    C = pd.concat(cells)
    C = C[C.index.isin(C.index[C.top == 1]) & C.index.isin(C.index[C.top == 0])]
    out["interaction"] = {}
    for key, x, covs, fe in SPECS:
        d = C.dropna(subset=["mean", x, *covs])
        Xm = np.column_stack([d[x], d.top, d[x] * d.top, d[list(covs)].to_numpy(float)]) if covs else \
            np.column_stack([d[x], d.top, d[x] * d.top])
        if fe:
            Xm = np.column_stack([Xm, pd.get_dummies(d.iso3, drop_first=True, dtype=float).to_numpy()])
        b, se, _ = ols_cluster(d["mean"].to_numpy(), Xm, d.iso3)
        dr = 100 * rng.normal(b[3], se[3], len(kbd)) / kbd / CLASSIC
        lo, hi = _interval(dr)
        out["interaction"][key] = {"diff_slope": float(b[3]), "se": float(se[3]),
                                   "share_diff": 100 * b[3] / kb / CLASSIC,
                                   "share_diff_lo": lo, "share_diff_hi": hi, "localities": int(d.index.nunique())}
    busy = X[X.ppm >= threshold].drop_duplicates("segment")
    loc = busy.groupby("loc").ppm.mean().rename("mean").to_frame()
    loc = loc[loc.index.isin(data.loc_table(X[X.ppm >= threshold], MINIMUM_TRACKS).index)].join(
        data.info[["lpop_ghsl", "iso3"]]).dropna()
    b, se, _ = ols_cluster(loc["mean"].to_numpy(), loc[["lpop_ghsl"]].to_numpy(float), loc.iso3)
    every = X.drop_duplicates("segment").groupby("loc").ppm.mean().rename("mean").to_frame()
    every = every[every.index.isin(data.loc_table(X, MINIMUM_TRACKS).index)].join(
        data.info[["lpop_ghsl", "iso3"]]).dropna()
    b2, se2, _ = ols_cluster(every["mean"].to_numpy(), every[["lpop_ghsl"]].to_numpy(float), every.iso3)
    out["crowding"] = {"busy_slope": float(b[1]), "busy_lo": float(b[1] - 1.96 * se[1]),
                       "busy_hi": float(b[1] + 1.96 * se[1]), "busy_localities": int(len(loc)),
                       "busy_mean": float(loc["mean"].mean()),
                       "all_slope": float(b2[1]), "all_lo": float(b2[1] - 1.96 * se2[1]),
                       "all_hi": float(b2[1] + 1.96 * se2[1]), "all_localities": int(len(every))}
    check("busy streets: the top third of segments by persons per minute = the busy-street threshold",
          cuts[2], threshold, 1e-12, src.label("crossings/segment_persons_per_min.csv.gz"))
    return out


def evidence_results(src, data, cal, R, lidar, check):
    res = {"footpath_lidar": footpath_lidar(src), "holdout": holdout(src, cal, check),
           "like_with_like": like_with_like(src, data, R, lidar, check),
           "class_constants": class_constants(src, data), "valid_shares": valid_shares(src, data)}
    response = step_response(src)
    res["conversions"] = conversions(R, res["like_with_like"], response, data)
    res["busy_streets"] = busy_streets(src, data, R, res["like_with_like"], check)
    res["step_response"] = {k: v for k, v in response.items() if k != "draws"}
    # the rise of step frequency per tenfold population that the classic relation implies (speed x 1.197), against the
    # observed % per tenfold of the step-frequency rows of the city-size table
    for tag, M in (("foot", "sf_v2_footpath"), ("cross", "sf_v2_crossers")):
        r_ = response[f"{tag}_R"]
        res["step_response"][f"{tag}_classic_rise_pct"] = {
            "value": 100 * (CLASSIC_RATIO ** r_["value"] - 1),
            "ci95": [100 * (CLASSIC_RATIO ** q - 1) for q in r_["ci95"]]}
        res["step_response"][f"{tag}_observed_pct"] = {k: float(v["pct"]) for k, v in R[M]["rows"].items()}
    for level, c in res["class_constants"].items():
        check(f"common-shift response, class {level}: interval table = conversion constants", c["E_common"],
              c["stored_point"], 1e-9, "results/full_run/lidar/conversion_constants.json")
    return save_json(res, src.output / "evidence_results.json")

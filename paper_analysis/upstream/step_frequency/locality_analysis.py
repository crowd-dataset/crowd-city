"""Step-frequency analysis of the localities: main rows, robustness rows, reliability and agreement of the measures, as
specified before the outputs were opened. Usage: locality_analysis.py v1|v2|strict
Input: segment_stats_<definition>.csv.gz (per stem x measure sums of the valid tracks), the mapping, GDP per head, an
interim table of box speeds, and lists of videos with a doubtful frame rate or playback speed. Mixed models are fitted
by
ML with exact block formulas (random intercepts only). Output: analysis_, table_ and locality_means_<definition>."""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402

RNG = np.random.default_rng(7)
MEAS = ("crossers", "other")
THR = {"primary": {"crossers": 30, "other": 100}, "low": {"crossers": 20, "other": 50},
       "high": {"crossers": 50, "other": 200}}
VEH = {0: "car", 1: "bus", 2: "truck", 3: "two-wheeler", 4: "bicycle", 5: "automated car", 6: "e-scooter",
       7: "monowheel", 8: "automated bus", 9: "automated truck", 10: "automated two-wheeler", 11: "scooter",
       12: "pedestrian"}


def plist(s):
    s = str(s).strip()
    if not s.startswith("["):
        return []
    return [x.strip() for x in s.strip("[]").split(",") if x.strip()]


# ---------------------------------------------------------------------------------------------- inputs
TAG = sys.argv[1]
S = pd.read_csv(INPUTS / f"step_frequency/segment_stats_{TAG}.csv.gz")
S["video"] = S.stem.str.rsplit("_", n=2).str[0]
S["fps"] = S.stem.str.rsplit("_", n=1).str[1].astype(int)
mp = pd.read_csv(INPUTS / "localities/mapping.csv")
vid_loc, vid_veh, vid_tod, vid_year = {}, {}, {}, {}
for r in mp.itertuples():
    vids = plist(r.videos)
    veh = plist(r.vehicle_type)
    yrs = plist(r.upload_date)
    tod = [ast.literal_eval(x) if x.startswith("[") else x for x in re.findall(r"\[[^\[\]]*\]",
                                                                               str(r.time_of_day)[1:-1])]
    for i, v in enumerate(vids):
        vid_loc.setdefault(v, set()).add(int(r.id))
        if i < len(veh):
            vid_veh[v] = int(veh[i])
        if i < len(yrs) and yrs[i][-4:].isdigit():
            vid_year[v] = int(yrs[i][-4:])
        if i < len(tod):
            vid_tod[v] = float(np.mean(tod[i])) if tod[i] else np.nan
noloc = S["loc"].isna()
placed = S.loc[noloc, "video"].map(lambda v: next(iter(vid_loc[v])) if len(vid_loc.get(v, ())) == 1 else np.nan)
res = {"no_locality": {"stems": int(S.loc[noloc, "stem"].nunique()), "tracks": int(S.loc[noloc, "n_all"].sum()),
                       "valid_tracks": int(S.loc[noloc, "n_valid"].sum()),
                       "stems_placed_by_video": int(S.loc[noloc & placed.notna(), "stem"].nunique()),
                       "valid_tracks_placed": int(S.loc[noloc & placed.notna(), "n_valid"].sum())}}
S.loc[noloc, "loc"] = placed
S = S[S["loc"].notna()].copy()
S["loc"] = S["loc"].astype(int)
S["veh"] = S.video.map(vid_veh)
S["night"] = S.video.map(vid_tod)
S["year"] = S.video.map(vid_year).where(lambda y: y >= 2005)  # a few upload dates are 0
loc_info = mp.set_index("id")[["locality", "lat", "lon", "iso3", "country", "population_locality", "avg_height"]]
gdp = pd.read_csv(INPUTS / "localities/gdp_per_head.csv").set_index("id")
loc_info = loc_info.join(gdp[["gdp_pc_ppp2021", "gdp_pc_usd", "gdp_ppp_source"]])
loc_info.loc[loc_info.iso3 == "CUB", ["gdp_pc_ppp2021", "gdp_pc_usd"]] = np.nan  # Cuba out: no comparable value
loc_info["key"] = loc_info.locality + "_" + loc_info.lat.astype(str) + "_" + loc_info.lon.astype(str)

# frame-timing and playback lists (videos)
timing_videos = set()
for k in (1, 2):
    timing_videos |= set(pd.read_csv(INPUTS / f"footage/rate_flagged_videos_{k}.csv").iloc[:, 0].astype(str))
    timing_videos |= {str(x[0]) for x in json.load(open(INPUTS / f"footage/rate_flagged_segments_{k}.json"))}
play_videos = set()
for k in (1, 2):
    for line in open(INPUTS / f"footage/playback_flagged_videos_{k}.jsonl"):
        if line.strip():
            play_videos.add(json.loads(line)["video"])
res["lists"] = {"timing_videos": len(timing_videos), "playback_videos": len(play_videos)}


# ---------------------------------------------------------------------------------------------- helpers
def loc_means(seg, col="c", n="n_valid", c2="c2"):
    g = seg.groupby("loc")[[col, c2, n]].sum()
    g = g[g[n] > 0]
    m = g[col] / g[n]
    var = (g[c2] / g[n] - m ** 2).clip(lower=0) * g[n] / (g[n] - 1).clip(lower=1)
    return pd.DataFrame({"mean": m, "n": g[n], "se2": var / g[n]})


def ols_cluster(y, X, groups, w=None):
    X = np.column_stack([np.ones(len(y)), X])
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    Wx = X * w[:, None]
    XtWX_inv = np.linalg.inv(X.T @ Wx)
    b = XtWX_inv @ (Wx.T @ y)
    e = y - X @ b
    meat = np.zeros((X.shape[1],) * 2)
    gs = pd.factorize(groups)[0]
    G = gs.max() + 1
    for g in range(G):
        k = gs == g
        s = (Wx[k] * e[k, None]).sum(0)
        meat += np.outer(s, s)
    n, p = X.shape
    V = XtWX_inv @ meat @ XtWX_inv * G / (G - 1) * (n - 1) / (n - p)
    return b, np.sqrt(np.diag(V)), G


def ri_slope(y, X, groups):
    """y = a + Xb + u_g + e, u ~ N(0, t2), e ~ N(0, s2); ML over lambda = t2/s2 (profiled). Returns b, se."""
    X = np.column_stack([np.ones(len(y)), X])
    gs = pd.factorize(groups)[0]
    idx = [np.where(gs == g)[0] for g in range(gs.max() + 1)]

    def parts(lam):
        A = np.zeros((X.shape[1],) * 2)
        c = np.zeros(X.shape[1])
        logdet = 0.0
        for k in idx:
            Xk, yk, m = X[k], y[k], len(k)
            f = lam / (1 + m * lam)
            sx, sy = Xk.sum(0), yk.sum()
            A += Xk.T @ Xk - f * np.outer(sx, sx)
            c += Xk.T @ yk - f * sx * sy
            logdet += np.log1p(m * lam)
        b = np.linalg.solve(A, c)
        q = 0.0
        for k in idx:
            r = y[k] - X[k] @ b
            q += r @ r - lam / (1 + len(k) * lam) * r.sum() ** 2
        return b, A, q, logdet

    def nll(t):
        _, _, q, ld = parts(np.exp(t))
        n = len(y)
        return 0.5 * (n * np.log(q / n) + ld)

    t = optimize.minimize_scalar(nll, bounds=(-12, 6), method="bounded").x
    b, A, q, _ = parts(np.exp(t))
    s2 = q / len(y)
    return b, np.sqrt(np.diag(np.linalg.inv(A) * s2)), float(np.exp(t))


def nested_ml(units):
    """units: list over level-1 groups (localities) of lists of (n, sum, sumsq) per level-2 group (video/segment).
    Model y = mu + u_l + v_lj + e. Returns variance shares (l, j, e) by ML."""

    def nll(p):
        mu, tl, tv, te = p[0], *np.exp(p[1:])
        tot = 0.0
        for vids in units:
            n = np.array([v[0] for v in vids], float)
            s = np.array([v[1] for v in vids]) - n * mu
            ss = np.array([v[2] for v in vids]) - 2 * mu * np.array([v[1] for v in vids]) + n * mu ** 2
            d = te + n * tv
            ld = np.sum((n - 1) * np.log(te) + np.log(d))
            qf = np.sum((ss - tv * s ** 2 / d) / te)
            A = np.sum(n / d)
            r1 = np.sum(s / d)
            ld += np.log1p(tl * A)
            qf -= tl * r1 ** 2 / (1 + tl * A)
            tot += ld + qf
        return 0.5 * tot

    allm = sum(v[1] for u in units for v in u) / sum(v[0] for u in units for v in u)
    p0 = np.array([allm, np.log(0.01), np.log(0.01), np.log(0.05)])
    r = optimize.minimize(nll, p0, method="L-BFGS-B")
    tl, tv, te = np.exp(r.x[1:])
    tot = tl + tv + te
    return {"locality": tl / tot, "group": tv / tot, "track": te / tot, "total_var": tot, "converged": bool(r.success)}


def slope_row(L, xcol, label, measure, weighted=False, covs=()):
    d = L.dropna(subset=[xcol, "mean", *covs])
    if len(d) < 10:
        return {"measure": measure, "spec": label, "n_localities": int(len(d))}
    X = d[[xcol, *covs]].to_numpy(float)
    w = 1 / d.se2.clip(lower=1e-6) if weighted else None
    b, se, G = ols_cluster(d["mean"].to_numpy(), X, d.iso3, w)
    gm = d["mean"].mean()
    row = {"measure": measure, "spec": label, "n_localities": int(len(d)), "n_countries": int(G), "slope_hz": b[1],
           "lo": b[1] - 1.96 * se[1], "hi": b[1] + 1.96 * se[1], "se": se[1], "pct": 100 * b[1] / gm,
           "pct_lo": 100 * (b[1] - 1.96 * se[1]) / gm, "pct_hi": 100 * (b[1] + 1.96 * se[1]) / gm}
    return row


def within_row(L, xcol, label, measure):
    d = L.dropna(subset=[xcol, "mean"])
    b, se, lam = ri_slope(d["mean"].to_numpy(), d[[xcol]].to_numpy(float), d.iso3)
    gm = d["mean"].mean()
    return {"measure": measure, "spec": label, "n_localities": int(len(d)), "n_countries": int(d.iso3.nunique()),
            "slope_hz": b[1], "lo": b[1] - 1.96 * se[1], "hi": b[1] + 1.96 * se[1], "se": se[1], "pct": 100 * b[1] /
            gm, "pct_lo": 100 * (b[1] - 1.96 * se[1]) / gm, "pct_hi": 100 * (b[1] + 1.96 * se[1]) / gm,
            "country_var_ratio": lam}


def build(seg, measure, thr, col="c", c2="c2"):
    L = loc_means(seg[seg.measure == measure], col=col, c2=c2)
    L = L[L.n >= thr].join(loc_info, how="left")
    L["lpop"] = np.log10(L.population_locality.where(L.population_locality > 0))
    L["lppp"] = np.log10(L.gdp_pc_ppp2021)
    L["lusd"] = np.log10(L.gdp_pc_usd)
    return L


# ---------------------------------------------------------------------------------------------- analyses
rows = []
Lp = {}
for m in MEAS:
    thr = THR["primary"][m]
    L = build(S, m, thr)
    Lp[m] = L
    base = slope_row(L, "lpop", "primary: log10 population, OLS country-clustered", m)
    rows.append(base)
    rows.append(within_row(L, "lpop", "within-country (country random intercept)", m))
    rows.append(slope_row(L, "lpop", "inverse-variance weighted", m, weighted=True))
    for t in ("low", "high"):
        rows.append(slope_row(build(S, m, THR[t][m]), "lpop", f"threshold {THR[t][m]}", m))
    rows.append(slope_row(L, "lppp", "log10 GDP pc PPP 2021$ (OLS clustered)", m))
    rows.append(within_row(L, "lppp", "log10 GDP pc PPP, within-country", m))
    rows.append(slope_row(L, "lusd", "log10 GDP pc current USD (robustness)", m))
    rows.append(slope_row(L, "lpop", "population + log10 GDP PPP", m, covs=("lppp",)))
    # (a) frame rate classes
    for lab, k in (("fps<=25", S.fps <= 25), ("fps 26-30", (S.fps > 25) & (S.fps <= 30)), ("fps>30", S.fps > 30)):
        rows.append(slope_row(build(S[k], m, thr), "lpop", f"(a) rate class {lab}", m))
    # (b) car videos only
    rows.append(slope_row(build(S[S.veh == 0], m, thr), "lpop", "(b) car videos only", m))
    # (d) without cad <= 1.35 (superset of octave-rule tracks)
    S2 = S.copy()
    S2["n_nolow"] = S2.n_valid - S2.nlow
    Ln = loc_means(S2[S2.measure == m], col="c_nolow", n="n_nolow", c2="c2_nolow")
    Ln = Ln[Ln.n >= thr].join(loc_info)
    Ln["lpop"] = np.log10(Ln.population_locality.where(Ln.population_locality > 0))
    rows.append(slope_row(Ln, "lpop", "(d) without tracks <= 1.35 Hz (octave superset)", m))
    # (e) day/night share and upload year (track-weighted locality covariates)
    seg = S[S.measure == m].copy()
    for cov in ("night", "year"):
        seg[cov + "_w"] = seg[cov] * seg.n_valid
    cw = seg.groupby("loc")[["night_w", "year_w", "n_valid"]].sum()
    L2 = L.join(pd.DataFrame({"night_share": cw.night_w / cw.n_valid, "upload_year": cw.year_w / cw.n_valid}))
    rows.append(slope_row(L2, "lpop", "(e) + night share + upload year", m, covs=("night_share", "upload_year")))
    # (f) national mean height
    rows.append(slope_row(L, "lpop", "(f) + mean height (mapping avg_height)", m, covs=("avg_height",)))
    # (g) without timing / playback list videos
    rows.append(slope_row(build(S[~S.video.isin(timing_videos | play_videos)], m, thr), "lpop",
                          "(g) without frame-timing and playback-list videos", m))
    # (c) valid rate by locality vs population
    vr = S[S.measure == m].groupby("loc")[["n_valid", "n_all"]].sum()
    vr = vr[vr.n_all >= 100].join(loc_info)
    vr["mean"] = vr.n_valid / vr.n_all
    vr["se2"] = vr["mean"] * (1 - vr["mean"]) / vr.n_all
    vr["lpop"] = np.log10(vr.population_locality.where(vr.population_locality > 0))
    r = slope_row(vr, "lpop", "(c) valid-track share (not Hz) on log10 population", m)
    rows.append(r)
    # (h) locality valid share as a covariate
    vs = S[S.measure == m].groupby("loc")[["n_valid", "n_all"]].sum()
    L3 = L.join((vs.n_valid / vs.n_all).rename("valid_share"))
    rows.append(slope_row(L3, "lpop", "(h) + locality valid share", m, covs=("valid_share",)))

T = pd.DataFrame(rows)
for m in MEAS:
    b0 = T[(T.measure == m) & T.spec.str.startswith("primary")].iloc[0]
    k = (T.measure == m) & T.spec.str.match(r"\(|threshold|inverse|within|population \+")
    T.loc[k, "moves_more_than_se"] = (T.loc[k, "slope_hz"] - b0.slope_hz).abs() > b0.se
T.loc[T.spec.str.startswith("(c) valid"), "moves_more_than_se"] = np.nan
T.to_csv(remade(f"step_frequency/table_{TAG}.csv"), index=False, float_format="%.5g")

# reliability: split-half by video, variance shares
rel = {}
for m in MEAS:
    thr = THR["primary"][m]
    seg = S[(S.measure == m) & S["loc"].isin(Lp[m].index)]
    V = seg.groupby(["loc", "video"])[["c", "c2", "n_valid"]].sum().reset_index()
    V = V[V.n_valid > 0]
    multi = V.groupby("loc").video.transform("size") >= 2
    V2 = V[multi]
    rs = []
    for _ in range(200):
        V2 = V2.assign(half=RNG.integers(0, 2, len(V2)))
        h = V2.groupby(["loc", "half"])[["c", "n_valid"]].sum()
        h = (h.c / h.n_valid).unstack().dropna()
        r = np.corrcoef(h[0], h[1])[0, 1]
        rs.append(2 * r / (1 + r))
    units_v = [list(zip(g.n_valid, g.c, g.c2)) for _, g in V.groupby("loc")]
    Sg = seg[seg.n_valid > 0]
    units_s = [list(zip(g.n_valid, g.c, g.c2)) for _, g in Sg.groupby("loc")]
    rel[m] = {"localities": int(V["loc"].nunique()), "localities_split": int(V2["loc"].nunique()),
              "split_half_sb_mean": float(np.mean(rs)), "split_half_sb_2_5": float(np.percentile(rs, 2.5)),
              "split_half_sb_97_5": float(np.percentile(rs, 97.5)),
              "shares_locality_video_track": nested_ml(units_v), "shares_locality_segment_track": nested_ml(units_s)}
    # (b) between-pedestrian correlation within a segment, by vehicle type (segment share given locality)
    byveh = {}
    for code, g in Sg.groupby("veh"):
        if g["loc"].nunique() >= 10 and g.n_valid.sum() >= 2000:
            byveh[VEH.get(int(code), str(code))] = {
                "segments": int(len(g)), "tracks": int(g.n_valid.sum()),
                **{k: v for k, v in nested_ml([list(zip(x.n_valid, x.c, x.c2)) for _, x in g.groupby("loc")]).items()
                   if k in ("group", "locality", "track")}}
    rel[m]["segment_share_by_vehicle"] = byveh
    # (b) cadence by vehicle type within locality (segment means, locality fixed effects, weights n_valid)
    g = Sg.assign(mean=Sg.c / Sg.n_valid).dropna(subset=["veh"])
    g = g[g.veh.isin([k for k, v in g.groupby("veh").size().items() if v >= 200])]
    dm = g["mean"] - g.groupby("loc")["mean"].transform("mean")
    vehfx = {}
    for code in sorted(g.veh.unique()):
        if code == 0:
            continue
        k = g.veh == code
        vehfx[VEH.get(int(code), str(code))] = float((dm[k]).mean() - dm[g.veh == 0].mean())
    rel[m]["vehicle_minus_car_within_locality_hz"] = vehfx
    # (a) track-level cadence vs rate within locality; (c) within-video cadence and valid share vs box height
    g = g.assign(dfps=g.fps - g.groupby("loc").fps.transform("mean"))
    rel[m]["segment_cadence_vs_fps_within_locality_hz_per_fps"] = float(np.polyfit(g.dfps, dm, 1)[0])
    Vv = seg.groupby("video")[["c", "n_valid", "hv", "hv2", "chv", "h", "h2", "h_v", "n_all"]].sum()
    Vv = Vv[Vv.n_valid >= 2]
    sxy = (Vv.chv - Vv.c * Vv.hv / Vv.n_valid).sum()
    sxx = (Vv.hv2 - Vv.hv ** 2 / Vv.n_valid).sum()
    Va = seg.groupby("video")[["n_valid", "h", "h2", "h_v", "n_all"]].sum()
    Va = Va[Va.n_all >= 2]
    rel[m]["within_video_cadence_per_box_height"] = float(sxy / sxx)
    rel[m]["within_video_valid_share_per_box_height"] = float(
        (Va.h_v - Va.h * Va.n_valid / Va.n_all).sum() / (Va.h2 - Va.h ** 2 / Va.n_all).sum())
    lows = seg.groupby("loc")[["nlow", "n_valid"]].sum()
    lows = lows[lows.n_valid >= thr]
    rel[m]["lowcad_share_by_locality"] = {"median": float((lows.nlow / lows.n_valid).median()),
                                          "p95": float((lows.nlow / lows.n_valid).quantile(0.95)),
                                          "overall": float(lows.nlow.sum() / lows.n_valid.sum())}
res["reliability_and_checks"] = rel

# agreement
a3 = pd.read_csv(INPUTS / "step_frequency/interim_box_speeds.csv.gz")
a3 = a3[~a3.long_drive.astype(bool)]
box = a3.groupby("city").speed.agg(["mean", "size"])
box = box[box["size"] >= 30]
key2loc = loc_info.reset_index().drop_duplicates("key").set_index("key")["id"]
box.index = box.index.map(key2loc)
agree = {}
both = Lp["crossers"][["mean"]].join(Lp["other"][["mean"]], lsuffix="_cross", rsuffix="_foot", how="inner")
agree["crossers_vs_footpath"] = {"n": int(len(both)), "pearson": float(both.corr().iloc[0, 1]),
                                 "spearman": float(stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0]),
                                 "mean_diff_hz": float((both.iloc[:, 0] - both.iloc[:, 1]).mean())}
for m in MEAS:
    j = Lp[m][["mean"]].join(box[["mean"]].rename(columns={"mean": "speed"}), how="inner").dropna()
    agree[f"{m}_vs_box_speed_interim"] = {"n": int(len(j)), "pearson": float(j.corr().iloc[0, 1]),
                                          "spearman": float(stats.spearmanr(j["mean"], j.speed)[0])}
res["agreement"] = agree
res["counts"] = {m: {"localities_included": int(len(Lp[m])), "countries": int(Lp[m].iso3.nunique()),
                     "valid_tracks_included": int(Lp[m].n.sum()),
                     "grand_mean_hz": float(Lp[m]["mean"].mean()), "sd_locality_means_hz": float(Lp[m]["mean"].std())}
                 for m in MEAS}
pd.concat({m: Lp[m][["mean", "n", "se2", "iso3", "population_locality", "gdp_pc_ppp2021"]] for m in MEAS}).to_csv(
    remade(f"step_frequency/locality_means_{TAG}.csv"), float_format="%.6g")
json.dump(res, open(remade(f"step_frequency/analysis_{TAG}.json"), "w"), indent=1, default=float)
pd.set_option("display.width", 250)
print(T[["measure", "spec", "n_localities", "slope_hz", "lo", "hi", "pct", "pct_lo", "pct_hi",
         "moves_more_than_se"]].to_string())
print(json.dumps(res, indent=1, default=float)[:6000])

"""The city-size analysis of one measure, as specified before it ran: rows (pooled, within country, thresholds, mixed
model, other population sources), composition of the localities, leave-one-out checks and the positive controls
(crowding: the segment's persons per minute; companion: companions.csv.gz, crossers only).

Usage: python city_size_analysis.py [--measure P_speed|sf_v1_crossers|sf_{v2,strict}_{crossers,footpath}]
P_speed is the crossing speed; sf_ is step frequency: v1 = first definition, v2 = the definition used, strict = the
strict variant. Outputs (suffix = measure): rows_, localities_, composition_, controls_ (.csv) and results_ (.json).
The speed conversion here is the early rounded value (0.52); utils/city_size/ converts with the constants of
utils/lidar/conversion.py."""
import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
from utils.city_size.measures import drives  # noqa: E402


ap = argparse.ArgumentParser()
ap.add_argument("--measure", default="P_speed")
ap.add_argument("--fast", action="store_true")
A = ap.parse_args()
M = A.measure
RNG = np.random.default_rng(20261215)
LIMIT = 4.5
AD_POINT, AD_LO, AD_HI = 0.52, 0.383, 0.669           # waymo_calibration.json: 0.5206 [0.3831, 0.6687]
MU_AD, S_AD = (np.log(AD_LO) + np.log(AD_HI)) / 2, (np.log(AD_HI) - np.log(AD_LO)) / 3.92
ND = 200_000
ADD = np.exp(RNG.normal(MU_AD, S_AD, ND))
FT = 0.3048
CLASSIC_FTS = 0.86                                     # Bornstein and Bornstein 1976
CLASSIC = CLASSIC_FTS * FT                             # m/s per tenfold population


def plist(s):
    s = str(s).strip()
    return [x.strip() for x in s.strip("[]").split(",") if x.strip()] if s.startswith("[") else []


def plist2(s):
    return [[float(v) for v in g.split(",") if v.strip()] for g in re.findall(r"\[([^\[\]]*)\]", str(s)[1:-1])]


# ------------------------------------------------------------------------------------------------ locality info
mp = pd.read_csv(INPUTS / "localities/mapping.csv")
info = mp.set_index("id")[["locality", "country", "iso3", "population_locality"]].copy()
G = pd.read_csv(INPUTS / "localities/ghsl_match.csv").set_index("id")
info = info.join(G[["ucdb_id", "ucdb_name", "ucdb_pop", "ucdb_area_km2", "match"]])
info["lpop_map"] = np.log10(info.population_locality.where(info.population_locality > 0))
info["lpop_ghsl"] = np.log10(info.ucdb_pop.where(info.ucdb_pop > 0))
info["ldens_ghsl"] = np.log10((info.ucdb_pop / info.ucdb_area_km2).where(info.ucdb_pop > 0))
# suburb: another mapping locality in the same urban centre has a larger mapping population
cen = info.dropna(subset=["ucdb_id"])
mx = cen.groupby("ucdb_id").population_locality.transform("max")
nloc = cen.groupby("ucdb_id").population_locality.transform("size")
info["suburb"] = False
info.loc[cen.index, "suburb"] = (cen.population_locality < mx) & (nloc > 1)
vid_year, vid_ch, seg_dur = {}, {}, {}
for r in mp.itertuples():
    vids, yrs, chs = plist(r.videos), plist(r.upload_date), plist(r.channel)
    st, en = plist2(r.start_time), plist2(r.end_time)
    for i, v in enumerate(vids):
        if i < len(yrs) and yrs[i][-4:].isdigit() and int(yrs[i][-4:]) >= 2005:
            vid_year[v] = int(yrs[i][-4:])
        if i < len(chs):
            vid_ch.setdefault(v, chs[i])
        if i < len(st) and i < len(en):
            for a, b in zip(st[i], en[i]):
                seg_dur[(v, int(a))] = (b - a) / 3600
DR = drives(pd.read_csv(INPUTS / "localities/mapping.csv", dtype=str, keep_default_na=False))

# ------------------------------------------------------------------------------------------------ measure
if M == "P_speed":
    X = pd.read_csv(INPUTS / "crossings/reliable_crossings.csv.gz", dtype={"video": str, "track": str})
    X = X[~(X.drive_hours > LIMIT)].rename(columns={"locality_id": "loc", "speed": "y"})
    PK = pd.read_csv(INPUTS / "crossings/picks.csv.gz", usecols=["segment", "video", "valid"], dtype={"video": str})
elif M.startswith("sf_"):
    if M == "sf_v1_crossers":
        X = pd.read_csv(INPUTS / "step_frequency/tracks_v1_crossers.csv.gz")
        X = X[(X.valid == 1) & X["loc"].notna()].copy()
    else:
        _, est, meas = M.split("_")
        X = pd.read_csv(INPUTS / f"step_frequency/tracks_{est}.csv.gz", dtype={"track": str})
        X = X[(X.crosser.astype(bool) == (meas == "crossers")) & X["loc"].notna()].copy()
    X["track"] = X.track.astype(str).str.replace(r"\.0$", "", regex=True)  # v1 ids are read as floats
    X["video"] = X.stem.str.rsplit("_", n=2).str[0]
    X["segment"] = X.stem
    X["hours"] = X.video.map(lambda v: DR.get(v, (None, np.nan))[1])
    X = X[~(X.hours > LIMIT)]
    X["loc"] = X["loc"].astype(int)
    X["iso3"] = X["loc"].map(info.iso3)
    X["channel"] = X.video.map(vid_ch).fillna(X.video)
    X = X.rename(columns={"cad_hz": "y", "med_h": "median_height"})
    PKC = pd.read_csv(INPUTS / "crossings/reliable_crossings_name_rate.csv.gz",
                      usecols=["segment", "persons_per_min"]).drop_duplicates("segment")
    X["persons_per_min"] = X.segment.map(PKC.set_index("segment").persons_per_min)
    PK = None
else:
    raise SystemExit(f"unknown measure {M}")
X["year"] = X.video.map(vid_year)
UNIT = "m/s" if M == "P_speed" else "Hz"
REAL = M == "P_speed"   # the calibration's average derivative applies to the speed estimate only


# ------------------------------------------------------------------------------------------------ helpers
def ols_cluster(y, Xm, groups):
    Xm = np.column_stack([np.ones(len(y)), Xm])
    XtXi = np.linalg.inv(Xm.T @ Xm)
    b = XtXi @ (Xm.T @ y)
    e = y - Xm @ b
    gs = pd.factorize(pd.Series(groups).to_numpy())[0]
    Gn = gs.max() + 1
    S = np.zeros((Gn, Xm.shape[1]))
    np.add.at(S, gs, Xm * e[:, None])
    n, p = Xm.shape
    V = XtXi @ (S.T @ S) @ XtXi * Gn / (Gn - 1) * (n - 1) / (n - p)
    return b, np.sqrt(np.diag(V)), Gn


def loc_table(T, thr):
    g = T.groupby("loc")
    L = pd.DataFrame({"mean": g.y.mean(), "n": g.size()})
    L = L[L.n >= thr].join(info)
    return L


def real_units(b, se, mean):
    """b, se as estimated -> real slope (b / 0.52), draws with AD log-normal; share of the classic relation."""
    out = {"slope": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "upper95_one_sided": b + 1.645 * se,
           "mde80": 2.80 * se, "pct_of_mean_per_tenfold": 100 * b / mean}
    if REAL:
        dr = RNG.normal(b, se, ND) / ADD
        out.update({"real": b / AD_POINT, "real_lo": float(np.quantile(dr, .025)),
                    "real_hi": float(np.quantile(dr, .975)), "real_upper95": float(np.quantile(dr, .95)),
                    "real_pct_of_mean": 100 * b / AD_POINT / mean, "share_classic": b / AD_POINT / CLASSIC,
                    "share_classic_upper95": float(np.quantile(dr, .95)) / CLASSIC, "real_mde80": 2.80 * se / AD_POINT,
                    "real_mde80_ad_lo": 2.80 * se / AD_LO, "real_mde80_share_classic": 2.80 * se / AD_POINT / CLASSIC})
    return out


def row(name, L, x, covs=(), fe=False, note=""):
    d = L.dropna(subset=["mean", x, *covs])
    Xm = d[[x, *covs]].to_numpy(float)
    if fe:
        dums = pd.get_dummies(d.iso3, drop_first=True, dtype=float).to_numpy()
        Xm = np.column_stack([Xm, dums])
    b, se, Gn = ols_cluster(d["mean"].to_numpy(), Xm, d.iso3)
    r = {"row": name, "x": x, "n_localities": len(d), "n_countries": int(d.iso3.nunique()), "note": note}
    if fe:
        r["countries_with_2plus"] = int((d.iso3.value_counts() >= 2).sum())
        r["localities_in_those"] = int(d.iso3.map(d.iso3.value_counts()).ge(2).sum())
    r.update(real_units(b[1], se[1], d["mean"].mean()))
    return r


def mixed(T, xcol):
    """ML: y = a + b x_loc + u_country + u_loc + u_video + e (nested). SE from the numerical observed information."""
    v = T.groupby(["iso3", "loc", "video"]).agg(n=("y", "size"), s=("y", "sum"), ss=("y", lambda z: (z ** 2).sum()),
                                                x=(xcol, "first")).reset_index()
    li = pd.factorize(v.iso3.astype(str) + "|" + v["loc"].astype(str))[0]
    ci = pd.factorize(v.iso3)[0]
    l2c = pd.Series(ci).groupby(li).first().to_numpy()
    n, s, ss, xv = v.n.to_numpy(float), v.s.to_numpy(), v.ss.to_numpy(), v.x.to_numpy(float)

    def nll(p):
        a, b = p[0], p[1]
        te, tv, tl, tc = np.exp(p[2:])
        mu = a + b * xv
        sr = s - n * mu
        ssr = ss - 2 * mu * s + n * mu ** 2
        d = te + n * tv
        A_, B_ = n / d, sr / d
        q = (ssr - tv * sr ** 2 / d) / te
        ld = (n - 1) * np.log(te) + np.log(d)
        A_, B_, Q, LD = (np.bincount(li, w) for w in (A_, B_, q, ld))
        f = 1 + tl * A_
        LD = LD + np.log(f)
        Q = Q - tl * B_ ** 2 / f
        A_ = A_ / f
        B_ = B_ / f
        A_, B_, Q, LD = (np.bincount(l2c, w) for w in (A_, B_, Q, LD))
        f = 1 + tc * A_
        return 0.5 * np.sum(LD + np.log(f) + Q - tc * B_ ** 2 / f)

    m0 = s.sum() / n.sum()
    v0 = ss.sum() / n.sum() - m0 ** 2
    p0 = np.array([m0, 0.0, np.log(v0 * .8), np.log(v0 * .05), np.log(v0 * .05), np.log(v0 * .05)])
    r0 = optimize.minimize(nll, p0, method="L-BFGS-B")
    r = optimize.minimize(nll, r0.x, method="BFGS")
    p = r.x
    k = len(p)
    h = 1e-4 * np.maximum(1, np.abs(p))
    Hm = np.zeros((k, k))
    grad = np.array([(nll(p + np.eye(k)[i] * h[i]) - nll(p - np.eye(k)[i] * h[i])) / (2 * h[i]) for i in range(k)])
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            Hm[i, j] = Hm[j, i] = (nll(p + ei + ej) - nll(p + ei - ej) - nll(p - ei + ej) + nll(p - ei - ej)) / (4 *
                                                                                                                 h[i] *
                                                                                                                 h[j])
    V = np.linalg.inv(Hm)
    te, tv, tl, tc = np.exp(p[2:])
    return p[1], float(np.sqrt(V[1, 1])), {"var_track": te, "var_video": tv, "var_locality": tl, "var_country": tc,
                                           "bfgs_flag": bool(r.success), "max_abs_grad": float(np.abs(grad).max()),
                                           "b_lbfgs": float(r0.x[1]),
                                           "min_eig_hessian": float(np.linalg.eigvalsh(Hm).min()),
                                           "videos": int(len(v))}


def iv(d, x, z, B=2000):
    def est(dd):
        y_, x_, z_ = dd["mean"].to_numpy(), dd[x].to_numpy(), dd[z].to_numpy()
        return np.cov(z_, y_)[0, 1] / np.cov(z_, x_)[0, 1]

    b = est(d)
    zc = d[z] - d[z].mean()
    xc = d[x] - d[x].mean()
    g1 = (zc * xc).sum() / (zc ** 2).sum()
    res = xc - g1 * zc
    F = g1 ** 2 / ((res ** 2).sum() / (len(d) - 2) / (zc ** 2).sum())
    cs = d.iso3.unique()
    gi = {c: np.where(d.iso3.to_numpy() == c)[0] for c in cs}
    bs = np.array([est(d.iloc[np.concatenate([gi[c] for c in RNG.choice(cs, len(cs))])]) for _ in range(B)])
    out = {"row": f"IV: {x} instrumented by {z}", "x": x, "n_localities": len(d), "n_countries": int(len(cs)),
           "slope": b, "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975)),
           "upper95_one_sided": float(np.quantile(bs, .95)), "first_stage_F_iid": float(F),
           "corr_x_z": float(np.corrcoef(d[x], d[z])[0, 1]), "pct_of_mean_per_tenfold": 100 * b / d["mean"].mean()}
    if REAL:
        dr = RNG.choice(bs, ND) / ADD
        out.update({"real": b / AD_POINT, "real_lo": float(np.quantile(dr, .025)),
                    "real_hi": float(np.quantile(dr, .975)), "real_upper95": float(np.quantile(dr, .95)),
                    "share_classic": b / AD_POINT / CLASSIC, "share_classic_upper95": float(np.quantile(dr, .95)) /
                    CLASSIC})
    return out


def within_video(T, col, cl="video", fe="video"):
    """y on col with fe fixed effects (video by default); SE clustered by cl. Returns b, se, n, videos contributing,
    clusters."""
    d = T.dropna(subset=[col, "y"]).copy()
    d["xd"] = d[col] - d.groupby(fe)[col].transform("mean")
    d["yd"] = d.y - d.groupby(fe).y.transform("mean")
    d = d[d.groupby(fe).xd.transform(lambda z: np.abs(z).max()) > 1e-12]
    x, y = d.xd.to_numpy(), d.yd.to_numpy()
    b = (x * y).sum() / (x ** 2).sum()
    e = y - b * x
    gs = pd.factorize(d[cl])[0]
    Gn = gs.max() + 1
    sc = np.bincount(gs, x * e)
    se = np.sqrt((sc ** 2).sum() / (x ** 2).sum() ** 2 * Gn / (Gn - 1))
    return float(b), float(se), int(len(d)), int(d.video.nunique()), int(Gn)


def control_row(name, b, se, n, nv, G, cl, mean, expected="negative"):
    z = b / se
    p1 = stats.norm.cdf(z) if expected == "negative" else stats.norm.sf(z)
    r = {"control": name, "cluster": cl, "b": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "n": n,
         "videos": nv, "clusters": G, "p_one_sided": float(p1), "passes": bool(p1 < 0.05),
         "pct_of_mean": 100 * b / mean}
    if REAL:
        r["real"] = b / AD_POINT
        dr = RNG.normal(b, se, ND) / ADD
        r["real_lo"], r["real_hi"] = (float(q) for q in np.quantile(dr, [.025, .975]))
    return r


# ------------------------------------------------------------------------------------------------ main rows
res = {"measure": M, "unit": UNIT, "classic_m_per_s_per_tenfold": CLASSIC, "ad": [AD_POINT, AD_LO, AD_HI],
       "ad_lognormal": [MU_AD, S_AD], "crossings_after_drive_limit": int(len(X))}
L50, L30, L100 = (loc_table(X, t) for t in (50, 30, 100))
L50.to_csv(remade(f"city_size/localities_{M}.csv"))
rows = [row("R0 reproduction, mapping", L50, "lpop_map"), row("R0 reproduction, GHSL", L50, "lpop_ghsl")]
rows.append(row("R1 primary: GHSL, >= 50, OLS clustered", L50, "lpop_ghsl"))
S1 = L50.dropna(subset=["lpop_ghsl"])
Tm = X[X["loc"].isin(S1.index)].assign(xg=lambda d: d["loc"].map(S1.lpop_ghsl))
if not A.fast:
    b2, se2, mm = mixed(Tm, "xg")
    r2 = {"row": "R2 crossing level, mixed (country, locality, video)", "x": "lpop_ghsl", "n_localities": len(S1),
          "n_countries": int(S1.iso3.nunique()), "n_crossings": int(len(Tm)),
          "note": json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in mm.items()})}
    r2.update(real_units(b2, se2, S1["mean"].mean()))
    rows.append(r2)
rows += [row("R3 threshold 30", L30, "lpop_ghsl"), row("R4 threshold 100", L100, "lpop_ghsl"),
         row("R5 within country (country fixed effects)", L50, "lpop_ghsl", fe=True),
         row("R6 mapping population (own sample)", L50, "lpop_map"),
         row("R6b mapping population (R1 sample)", S1, "lpop_map"),
         row("R7 GHSL density (per km2)", L50, "ldens_ghsl"),
         row("R8 GHSL without suburbs", L50[~L50.suburb.astype(bool)], "lpop_ghsl",
             note=f"{int(L50.suburb.astype(bool).sum())} suburbs left out")]
both = L50.dropna(subset=["lpop_ghsl", "lpop_map"])
rows += [iv(both, "lpop_ghsl", "lpop_map"), iv(both, "lpop_map", "lpop_ghsl")]
# ---- additions after the plan: within-country mapping, between-country, log difference
rows.append(row("A1 within country, mapping population (after plan)", L50, "lpop_map", fe=True))
rows.append(row("A1b within country, mapping, R1 sample (after plan)", S1, "lpop_map", fe=True))
for xx, base in (("lpop_ghsl", S1), ("lpop_map", L50), ("lpop_map", S1)):
    cm = base.dropna(subset=[xx]).groupby("iso3").agg(mean=("mean", "mean"), x=(xx, "mean")).reset_index()
    cm[xx] = cm.x
    r_ = row(f"A2 between countries, country means, {xx} ({'R1 sample' if base is S1 else 'own'}) (after plan)", cm,
             xx)
    rows.append(r_)
dd = both.assign(ldiff=both.lpop_ghsl - both.lpop_map)
rows.append(row("A3 log10 GHSL - log10 mapping (after plan)", dd, "ldiff"))
TAB = pd.DataFrame(rows)
TAB.to_csv(remade(f"city_size/rows_{M}.csv"), index=False, float_format="%.5g")
res["suburbs_in_L50"] = L50.loc[L50.suburb.astype(bool),
                                ["locality", "country", "ucdb_name"]].astype(str).values.tolist()

# ------------------------------------------------------------------------------------------------ shape
x = S1.lpop_ghsl
res["population_range"] = {k: float(10 ** v) for k, v in zip(["min", "p05", "median", "p95", "max"],
                                                             np.quantile(x, [0, .05, .5, .95, 1]))}
edges = [0, 1e5, 3e5, 1e6, 3e6, 1e7, 1e12]
labs = ["<0.1 M", "0.1-0.3 M", "0.3-1 M", "1-3 M", "3-10 M", ">10 M"]
S1 = S1.assign(cls=pd.cut(S1.ucdb_pop, edges, labels=labs, right=False))
cl = []
D_ = pd.get_dummies(S1.cls, dtype=float)
for lab in labs:
    k = S1.cls == lab
    if k.sum() == 0:
        cl.append({"class": lab, "n": 0})
        continue
    yy = S1["mean"][k].to_numpy()
    g = S1.iso3[k]
    if g.nunique() > 1:
        b, se, Gn = ols_cluster(yy, np.zeros((len(yy), 0)), g)
    else:  # one country: plain SE
        b, se = np.array([yy.mean()]), np.array([yy.std(ddof=1) / np.sqrt(len(yy))])
    cl.append({"class": lab, "n": int(k.sum()), "countries": int(g.nunique()), "mean": float(b[0]),
               "lo": float(b[0] - 1.96 * se[0]), "hi": float(b[0] + 1.96 * se[0]),
               "median_pop": float(S1.ucdb_pop[k].median())})
res["classes"] = cl
xc = x - x.mean()
b, se, _ = ols_cluster(S1["mean"].to_numpy(), np.column_stack([xc, xc ** 2]), S1.iso3)
res["quadratic"] = {"linear": b[1], "linear_ci": [b[1] - 1.96 * se[1], b[1] + 1.96 * se[1]], "quad": b[2],
                    "quad_ci": [b[2] - 1.96 * se[2], b[2] + 1.96 * se[2]], "x_centre": float(x.mean())}


def loclin(xs, ys, grid, bw=0.5):
    out = []
    for g0 in grid:
        u = (xs - g0) / bw
        w = np.where(np.abs(u) < 1, (1 - np.abs(u) ** 3) ** 3, 0)
        if (w > 0).sum() < 5:
            out.append(np.nan)
            continue
        W = w.sum()
        mx = (w * xs).sum() / W
        my = (w * ys).sum() / W
        sxx = (w * (xs - mx) ** 2).sum()
        bb = (w * (xs - mx) * (ys - my)).sum() / sxx if sxx > 0 else 0
        out.append(my + bb * (g0 - mx))
    return np.array(out)


grid = np.linspace(x.min(), x.max(), 60)
xs, ys = x.to_numpy(), S1["mean"].to_numpy()
fit = loclin(xs, ys, grid)
cs = S1.iso3.unique()
gi = {c: np.where(S1.iso3.to_numpy() == c)[0] for c in cs}
bs = []
for _ in range(500):
    idx = np.concatenate([gi[c] for c in RNG.choice(cs, len(cs))])
    bs.append(loclin(xs[idx], ys[idx], grid))
bs = np.array(bs)
res["smooth"] = {"grid": grid.tolist(), "fit": fit.tolist(), "lo90": np.nanquantile(bs, .05, axis=0).tolist(),
                 "hi90": np.nanquantile(bs, .95, axis=0).tolist(), "bandwidth_dex": 0.5}

# ------------------------------------------------------------------------------------------------ composition
C = S1.copy()
g = X[X["loc"].isin(C.index)].groupby("loc")
C["crossings"] = g.size()
C["night_share"] = g.night.mean() if "night" in X else np.nan
C["fps_gt30_share"] = (X.fps > 31).groupby(X["loc"]).mean() if "fps" in X else np.nan
C["box_height"] = g.median_height.mean()
C["log_crowding"] = np.log10(g.persons_per_min.mean()) if "persons_per_min" in X else np.nan
C["upload_year"] = g.year.mean()
C["channels"] = g.channel.nunique()
# footage hours of the locality's analysed segments (segment_stats_v1.csv.gz = all detection files), drive limit
SS = pd.read_csv(INPUTS / "step_frequency/segment_stats_v1.csv.gz", usecols=["stem", "loc"]).drop_duplicates("stem")
SS["video"] = SS.stem.str.rsplit("_", n=2).str[0]
SS["start"] = SS.stem.str.rsplit("_", n=2).str[1].astype(int)
SS["hours_drive"] = SS.video.map(lambda v: DR.get(v, (None, np.nan))[1])
SS = SS[~(SS.hours_drive > LIMIT)]
SS["dur_h"] = [seg_dur.get((v, s), np.nan) for v, s in zip(SS.video, SS.start)]
res["segments_without_duration"] = int(SS.dur_h.isna().sum())
C["footage_h"] = SS.groupby("loc").dur_h.sum()
C["crossings_per_h"] = C.crossings / C.footage_h
if PK is not None:
    PK2 = PK.copy()
    PK2["hours"] = PK2.video.map(lambda v: DR.get(v, (None, np.nan))[1])
    PK2 = PK2[~(PK2.hours > LIMIT)]
    PK2["loc"] = PK2.segment.map(X.drop_duplicates("segment").set_index("segment")["loc"])
    C["reliable_share"] = PK2.groupby("loc").valid.mean()
COVS = [c for c in ["crossings_per_h", "reliable_share", "night_share", "fps_gt30_share", "box_height", "log_crowding",
                    "upload_year", "channels"] if c in C and C[c].notna().any()]
comp = []
for c in COVS:
    d = C.dropna(subset=[c])
    b, se, Gn = ols_cluster(d[c].to_numpy(float), d[["lpop_ghsl"]].to_numpy(float), d.iso3)
    comp.append({"covariate": c, "slope_per_tenfold": b[1], "lo": b[1] - 1.96 * se[1], "hi": b[1] + 1.96 * se[1],
                 "sd": float(d[c].std()), "slope_in_sd": b[1] / d[c].std(), "n": len(d)})
res["composition"] = comp
Cz = C.copy()
for c in COVS:
    Cz[c] = (Cz[c] - Cz[c].mean()) / Cz[c].std()
rows_c = row("R1 + all composition covariates", Cz, "lpop_ghsl", covs=COVS)
res["all_covariates"] = rows_c
C.to_csv(remade(f"city_size/composition_{M}.csv"))

# leave one out
loo_c = []
for c in S1.iso3.unique():
    d = S1[S1.iso3 != c]
    b, se, _ = ols_cluster(d["mean"].to_numpy(), d[["lpop_ghsl"]].to_numpy(float), d.iso3)
    loo_c.append((c, b[1]))
loo_c = sorted(loo_c, key=lambda t: t[1])
res["leave_one_country_out"] = {"min": loo_c[0], "max": loo_c[-1], "n": len(loo_c)}
loo_ch = []
XX = X[X["loc"].isin(info.index[info.lpop_ghsl.notna()])]
chs = XX.channel.value_counts()
chs = chs.index if not A.fast else chs.index[:50]
gl = XX.groupby(["loc", "channel"]).y.agg(["sum", "size"]).reset_index()
tot = gl.groupby("loc")[["sum", "size"]].sum()
for ch in chs:
    sub = gl[gl.channel == ch].set_index("loc")[["sum", "size"]]
    t2 = tot.sub(sub.reindex(tot.index).fillna(0))
    t2 = t2[t2["size"] >= 50]
    d = info.loc[t2.index].assign(mean=t2["sum"] / t2["size"])
    b, se, _ = ols_cluster(d["mean"].to_numpy(), d[["lpop_ghsl"]].to_numpy(float), d.iso3)
    loo_ch.append((ch, b[1], int(sub["size"].sum()), len(d)))
loo_ch = sorted(loo_ch, key=lambda t: t[1])
res["leave_one_channel_out"] = {"min": loo_ch[0], "max": loo_ch[-1], "channels": len(loo_ch)}

# ------------------------------------------------------------------------------------------------ positive controls
if True:
    X["lcrowd"] = np.log10(X.persons_per_min.where(X.persons_per_min > 0))
    mean = X.y.mean()
    ctl = []
    for cl_ in ("video", "loc"):
        ctl.append(control_row("6a crowding: log10 persons/min, video FE", *within_video(X, "lcrowd", cl_), cl_, mean))
    CP = INPUTS / ("crossings/companions.csv.gz" if M == "P_speed" else "crossings/companions_name_rate.csv.gz")
    if CP.exists() and not M.endswith("footpath"):
        K = pd.read_csv(CP, dtype={"track": str, "segment": str})
        # Step-frequency tracks carry joined ids; a raw id could match another person. The stored table of the first
        # definition (sf_v1) was made before this rule and is not used.
        if M not in ("P_speed", "sf_v1_crossers"):
            K = K[K.ids == "joined"]
        Xk = X.merge(K, on=["segment", "track"], how="left")
        res["companion_coverage"] = {"P_tracks": int(len(X)), "found": int((Xk.frames > 0).sum()),
                                     "ids": Xk.ids.value_counts().to_dict() if "ids" in Xk else None}
        Xk = Xk[Xk.frames > 0]
        for sub, XS in (("all P", Xk), ("joined ids only", Xk[Xk.ids == "joined"])):
            for k in ("primary", "strict", "loose"):
                res.setdefault("companion_share", {})[f"{k}, {sub}"] = float(XS[f"comp_{k}"].mean())
                for cl_ in ("video", "loc"):
                    ctl.append(control_row(f"6b companion ({k}) vs not, video FE, {sub}",
                                           *within_video(XS, f"comp_{k}", cl_), cl_, mean))
            Xa = XS[(XS.comp_primary == 1) | (XS.any_near_loose == 0)]
            res.setdefault("clearly_alone_share", {})[sub] = float((XS.any_near_loose == 0).mean())
            ctl.append(control_row(f"6b companion (primary) vs clearly alone, video FE, {sub}",
                                   *within_video(Xa, "comp_primary", "video"), "video", mean))
        # exploratory (after the plan): locality FE instead of video FE
        ctl.append(control_row("6b companion (primary) vs not, LOCALITY FE (after plan), all P",
                               *within_video(Xk, "comp_primary", "video", fe="loc"), "video", mean))
        # 6c: share accompanied by city size
        sh = Xk.groupby("loc").comp_primary.mean()
        d = S1.join(sh.rename("acc"), how="inner").dropna(subset=["acc"])
        b, se, _ = ols_cluster(d.acc.to_numpy(), d[["lpop_ghsl"]].to_numpy(float), d.iso3)
        res["6c_share_accompanied_vs_logpop"] = {"slope": b[1], "lo": b[1] - 1.96 * se[1], "hi": b[1] + 1.96 * se[1],
                                                 "mean_share": float(d.acc.mean()), "n": len(d)}
    d = C.dropna(subset=["log_crowding"])
    b, se, _ = ols_cluster(d.log_crowding.to_numpy(), d[["lpop_ghsl"]].to_numpy(float), d.iso3)
    res["6c_log_crowding_vs_logpop"] = {"slope": b[1], "lo": b[1] - 1.96 * se[1], "hi": b[1] + 1.96 * se[1],
                                        "n": len(d)}
    # ---- additions after the plan was written: exploratory
    nseg = X.groupby("video").segment.nunique()
    res["after_plan_crowding"] = {"videos": int(len(nseg)), "share_videos_one_segment": float((nseg == 1).mean()),
                                  "sd_within_video_lcrowd": float((X.lcrowd -
                                                                   X.groupby("video").lcrowd.transform("mean")).std())}
    ctl.append(control_row("6a crowding, LOCALITY FE (after plan)", *within_video(X, "lcrowd", "video", fe="loc"),
                           "video", mean))
    d = X.dropna(subset=["lcrowd"]).copy()
    d["xd"] = d.lcrowd - d.groupby("loc").lcrowd.transform("mean")
    d["yd"] = d.y - d.groupby("loc").y.transform("mean")
    d["q"] = pd.qcut(d.xd, 5, labels=False)
    res["after_plan_crowding"]["quintiles_within_locality"] = d.groupby("q").yd.mean().round(5).tolist()
    res["controls"] = ctl
    pd.DataFrame(ctl).to_csv(remade(f"city_size/controls_{M}.csv"), index=False, float_format="%.5g")

json.dump(res, open(remade(f"city_size/results_{M}.json"), "w"), indent=1, default=lambda o: o.item()
          if hasattr(o, "item") else str(o))
pd.set_option("display.width", 250)
print(TAB[["row", "n_localities", "slope", "lo", "hi", "upper95_one_sided"] +
          (["real", "real_upper95", "share_classic_upper95", "real_mde80"] if REAL else [])].to_string())

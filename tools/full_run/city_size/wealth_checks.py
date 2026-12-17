"""The income gradient of each measure (GDP per head, PPP) with covariates, and the city-size slope with the
between-country part removed three ways; specified before it ran.
Outputs: wealth_rows.csv, wealth_city_size.csv, wealth_checks.json.
Crowding of a segment (persons per minute) comes from the crossings with a reliable speed: for crossing speed from the
table at the exact frame rate, for step frequency from the table at the rounded
rate, as in utils/city_size/measures.py."""
import sys
import ast
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
from utils.city_size.measures import drives  # noqa: E402

LIMIT, EL = 4.5, 0.355


def plist(s):
    s = str(s).strip()
    return [x.strip() for x in s.strip("[]").split(",") if x.strip()] if s.startswith("[") else []


mp = pd.read_csv(INPUTS / "localities/mapping.csv")
info = mp.set_index("id")[["locality", "iso3", "continent", "lat", "population_locality", "avg_height"]].copy()
G = pd.read_csv(INPUTS / "localities/ghsl_match.csv").set_index("id")
info["lpop_ghsl"] = np.log10(G.ucdb_pop.where(G.ucdb_pop > 0)).reindex(info.index)
info["lpop_map"] = np.log10(info.population_locality.where(info.population_locality > 0))
gdp = pd.read_csv(INPUTS / "localities/gdp_per_head.csv").set_index("id")
info["lppp"] = np.log10(gdp.gdp_pc_ppp2021).reindex(info.index)
info.loc[info.iso3 == "CUB", "lppp"] = np.nan
info["abslat"] = info.lat.abs()
# video-level night and year (as locality_analysis.py)
vid_tod, vid_year = {}, {}
for r in mp.itertuples():
    vids, yrs = plist(r.videos), plist(r.upload_date)
    tod = [ast.literal_eval(x) if x.startswith("[") else x for x in re.findall(r"\[[^\[\]]*\]",
                                                                               str(r.time_of_day)[1:-1])]
    for i, v in enumerate(vids):
        if i < len(yrs) and yrs[i][-4:].isdigit() and int(yrs[i][-4:]) >= 2005:
            vid_year[v] = int(yrs[i][-4:])
        if i < len(tod):
            vid_tod[v] = float(np.mean(tod[i])) if tod[i] else np.nan
SS = pd.read_csv(INPUTS / "step_frequency/segment_stats_v1.csv.gz",
                 usecols=["stem", "loc"]).drop_duplicates("stem").dropna()
SS["video"] = SS.stem.str.rsplit("_", n=2).str[0]
SS["night"] = SS.video.map(vid_tod)
SS["year"] = SS.video.map(vid_year)
info = info.join(SS.groupby(SS["loc"].astype(int))[["night", "year"]].mean().rename(columns={"night": "night_share",
                                                                                             "year": "upload_year"}))
P = pd.read_csv(INPUTS / "crossings/reliable_crossings.csv.gz")
P = P[~(P.drive_hours > LIMIT)]


def crowding(T):
    return np.log10(T.drop_duplicates("segment").groupby("locality_id").persons_per_min.mean())


N = pd.read_csv(INPUTS / "crossings/reliable_crossings_name_rate.csv.gz")
info["lcrowd"] = crowding(N[~(N.drive_hours > LIMIT)])
# reliable share of the crossings
PK = pd.read_csv(INPUTS / "crossings/picks.csv.gz", usecols=["segment", "video", "valid"], dtype={"video": str})
DR = drives(pd.read_csv(INPUTS / "localities/mapping.csv", dtype=str, keep_default_na=False))
PK["hours"] = PK.video.map(lambda v: DR.get(v, (None, np.nan))[1])
PK = PK[~(PK.hours > LIMIT)]
PK["loc"] = PK.segment.map(P.drop_duplicates("segment").set_index("segment").locality_id)
rel_share_P = PK.groupby("loc").valid.mean()


def sf(est, meas):
    L = pd.read_csv(INPUTS / f"step_frequency/locality_means_{est}.csv", index_col=[0, 1]).loc[meas][["mean", "n"]]
    L.index = L.index.astype(int)
    S = pd.read_csv(INPUTS / f"step_frequency/segment_stats_{est}.csv.gz", usecols=["measure", "loc", "n_valid",
                                                                                    "n_all"])
    S = S[S.measure == meas].dropna().groupby("loc")[["n_valid", "n_all"]].sum()
    S.index = S.index.astype(int)
    return L.join((S.n_valid / S.n_all).rename("vshare"))


M = {"v2 crossers": sf("v2", "crossers"), "strict crossers": sf("strict", "crossers"),
     "v2 footpath": sf("v2", "other"), "strict footpath": sf("strict", "other")}
LP = pd.read_csv(INPUTS / "city_size/localities_P_speed.csv", index_col=0)[["mean", "n"]]
M["speed P"] = LP.join(rel_share_P.rename("vshare"))
M = {k: v.join(info.assign(lcrowd=crowding(P).reindex(info.index)) if k == "speed P" else info) for k, v in M.items()}


def ols(d, y, xs, w=None, cluster="iso3"):
    X = np.column_stack([np.ones(len(d)), d[xs].to_numpy(float)])
    yv = d[y].to_numpy(float)
    w = np.ones(len(d)) if w is None else np.asarray(w, float)
    Wx = X * w[:, None]
    XtWXi = np.linalg.inv(X.T @ Wx)
    b = XtWXi @ (Wx.T @ yv)
    e = yv - X @ b
    gs = pd.factorize(d[cluster])[0] if cluster else np.arange(len(d))
    Gn = gs.max() + 1
    Sm = np.zeros((Gn, X.shape[1]))
    np.add.at(Sm, gs, Wx * e[:, None])
    n, p = X.shape
    V = XtWXi @ (Sm.T @ Sm) @ XtWXi * Gn / (Gn - 1) * (n - 1) / (n - p)
    return b, np.sqrt(np.diag(V))


def fe(d, col):
    return pd.get_dummies(d[col], prefix=col, drop_first=True, dtype=float)


def slope(d, xs, xname="lppp", y="mean", fes=()):
    need = ["mean", *[x for x in xs], *fes, "iso3"]
    d = d.dropna(subset=need).copy()
    cols = list(xs)
    for f in fes:
        D = fe(d, f)
        d = d.join(D)
        cols += list(D.columns)
    cols = [c for c in cols if d[c].std() > 0 or c == xname]
    b, se = ols(d, y, cols)
    k = cols.index(xname) + 1
    m = d[y].mean()
    return {"n": len(d), "countries": int(d.iso3.nunique()), "b": b[k], "se": se[k], "lo": b[k] - 1.96 * se[k],
            "hi": b[k] + 1.96 * se[k], "pct": 100 * b[k] / m, "pct_lo": 100 * (b[k] - 1.96 * se[k]) / m,
            "pct_hi": 100 * (b[k] + 1.96 * se[k]) / m}


ROWS = [("1 alone", []), ("2a + log10 pop GHSL", ["lpop_ghsl"]), ("2b + log10 pop mapping", ["lpop_map"]),
        ("3 + national mean height", ["avg_height"]), ("4 + valid/reliable share", ["vshare"]),
        ("5 + log10 crowding", ["lcrowd"]), ("6 + night share + upload year", ["night_share", "upload_year"]),
        ("7 + |latitude| (climate stand-in)", ["abslat"]), ("8 + region (continent) FE", "FE"),
        ("9 all of 2a, 3-7", ["lpop_ghsl", "avg_height", "vshare", "lcrowd", "night_share", "upload_year", "abslat"])]
out = []
common = set.intersection(*[set(M[k].dropna(subset=["mean", "lppp"]).index) for k in ("v2 crossers", "v2 footpath",
                                                                                      "speed P")])
for name, d in M.items():
    base = None
    for lab, cv in ROWS:
        r = slope(d, ["lppp"], fes=("continent",)) if cv == "FE" else slope(d, ["lppp", *cv])
        base = base or r
        r.update(measure=name, row=lab, moves=abs(r["b"] - base["b"]) > base["se"] if lab != "1 alone" else None)
        out.append(r)
    if name == "speed P":
        hbar = d.avg_height.mean()
        ds = d.assign(mean=d["mean"] * (d.avg_height / hbar) ** EL)
        r = slope(ds, ["lppp"])
        r.update(measure=name, row="3s stature-corrected outcome", moves=abs(r["b"] - base["b"]) > base["se"])
        out.append(r)
    # 10 country level
    c = d.dropna(subset=["mean", "lppp"]).groupby("iso3").agg(mean=("mean", "mean"), lppp=("lppp", "mean"),
                                                              k=("mean", "size")).reset_index()
    for wlab, w in (("unweighted", None), ("weighted by localities", c.k)):
        b, se = ols(c, "mean", ["lppp"], w=w, cluster=None)
        out.append({"measure": name, "row": f"10 country means, {wlab}", "n": len(c), "countries": len(c), "b": b[1],
                    "se": se[1], "lo": b[1] - 1.96 * se[1], "hi": b[1] + 1.96 * se[1], "pct": 100 * b[1] /
                    c["mean"].mean(), "spearman": float(stats.spearmanr(c["mean"], c.lppp)[0]), "moves": None})
    if not name.startswith("strict"):
        dc = d.loc[d.index.isin(common)]
        for lab, cv in (ROWS[0], ROWS[-1]):
            r = slope(dc, ["lppp", *cv])
            r.update(measure=name, row=f"11 common sample: {lab}", moves=None)
            out.append(r)
T = pd.DataFrame(out)[["measure", "row", "n", "countries", "b", "se", "lo", "hi", "pct", "pct_lo", "pct_hi",
                       "spearman", "moves"]]
T.to_csv(remade("wealth/wealth_rows.csv"), index=False, float_format="%.5g")

# city size with the between-country part removed three ways
cs = []
for name, d in M.items():
    for lab, xs, fes in (("country FE", ["lpop_ghsl"], ("iso3",)), ("+ log10 GDP", ["lpop_ghsl", "lppp"], ()),
                         ("+ region FE", ["lpop_ghsl"], ("continent",))):
        dd = d.dropna(subset=["lppp"])  # same sample for the three ways
        r = slope(dd, xs, xname="lpop_ghsl", fes=fes)
        r.update(measure=name, spec=lab)
        cs.append(r)
C = pd.DataFrame(cs)[["measure", "spec", "n", "countries", "b", "lo", "hi", "pct", "pct_lo", "pct_hi"]]
C.to_csv(remade("wealth/wealth_city_size.csv"), index=False, float_format="%.5g")

# P: crowding and GDP
d = M["speed P"].dropna(subset=["lcrowd", "lppp"])
b, se = ols(d, "lcrowd", ["lppp"])
res = {"P_crowding_on_lppp": {"n": len(d), "slope_log10_per_tenfold_gdp": b[1], "lo": b[1] - 1.96 * se[1],
                              "hi": b[1] + 1.96 * se[1], "r": float(d.lcrowd.corr(d.lppp)),
                              "r_crowding_speed": float(d.lcrowd.corr(d["mean"])),
                              "slope_speed_on_lcrowd_given_lppp": None}, "common_sample": len(common),
       "regions": "mapping continent column (World Bank metadata not downloaded)"}
b2, se2 = ols(d, "mean", ["lppp", "lcrowd"])
res["P_crowding_on_lppp"]["slope_speed_on_lcrowd_given_lppp"] = [b2[2], b2[2] - 1.96 * se2[2], b2[2] + 1.96 * se2[2]]
res["P_crowding_on_lppp"]["slope_speed_on_lppp_given_lcrowd"] = [b2[1], b2[1] - 1.96 * se2[1], b2[1] + 1.96 * se2[1]]
for k in ("v2 crossers", "v2 footpath"):
    dk = M[k].dropna(subset=["lcrowd", "lppp"])
    res[f"{k}_crowding_on_lppp_r"] = float(dk.lcrowd.corr(dk.lppp))
json.dump(res, open(remade("wealth/wealth_checks.json"), "w"), indent=1, default=float)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
print(T.round(4).to_string())
print(C.round(4).to_string())
print(json.dumps(res, indent=1, default=float))

"""Walking pace in small settlements: the outcomes of the two stages of the extension below 50,000 inhabitants, from
the stored tables in results/full_run/small_settlements/ and the stored tables of the main analysis.

First stage (docs/protocol_small_settlements.md): step frequency from the box files of the new localities and the main
sample, settlement size S, size classes with the merge rule, the primary model and checks (i) to (v), outcomes O1 to
O6, slopes as shares of the 1976 relation with three conversions, the decision rules, the smallest detectable slope
and the share of valid readings by class. Check (vi) and O7 need the GHS-SMOD grid, which could not be obtained.

Second stage (docs/protocol_small_settlements_stage2.md): crossing speed (production model, also divided by K, and the
absolute speed model) and the step frequency of footpath walkers and crossers from the video windows of the new
localities below 50,000, against the main analysis's settlements of 1 to 5 million (and of 200,000 or more), with the
decision rules (a) to (c).

Exploratory analyses, defined after the results of the first stage, are marked as such: the village contrast by
continent, within channels and with covariates, the country sign test and deciles of settlement size. The data of the
figure of pace against settlement size are made here too.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from utils.city_size.measures import DRIVE_LIMIT_HOURS, drives, split_list

FT = 0.3048
CLASSIC = 0.86 * FT                # m/s per tenfold population, Bornstein and Bornstein 1976
LOCALITY_MINIMUM_CROSSINGS = 50
ELASTICITIES = {"within_persons": 2.17, "between_crossers": 3.40, "between_non_crossers": 8.88}
DETECTABLE = 2.80                  # standard errors: slope found with 80 % power at the two-sided 5 % level
EDGES = [0, 5e3, 2e4, 5e4, 2e5, 1e6, 5e6, np.inf]
REFERENCE = (1e6, 5e6)
MINIMUM = {"pedestrians": 200, "localities": 20, "countries": 5}
KNOT = 5e4
MATCHED = ("contains", "nearest_within_10km")
Z = stats.norm.ppf(0.975)
SMOD_NOTE = "not available: GHSL server down until 3 Jan 2027"
STAGE1_MODELS = ["primary", "i_mixed", "ii_localities_equal", "iii_within_countries", "iv_covariates", "v_daytime"]
STAGE2_CLASSES = [(0, 5e3, "<5k"), (5e3, 2e4, "5k-20k"), (2e4, 5e4, "20k-50k")]
STAGE2_REFERENCES = {"1M-5M": (1e6, 5e6), ">=200k": (2e5, np.inf)}
STAGE2_MODELS = ["primary", "mixed", "within_countries", "within_channel", "localities_equal"]
FOLDER = "small_settlements"


def pct(v):
    return 100 * (np.exp(v) - 1)


# ----------------------------------------------------------------------------------------------- places
def places(src):
    """Settlement size S of every locality: urban-centre population when matched, else the listed population."""
    m = src.csv("localities/mapping.csv.gz", usecols=["id", "iso3", "continent", "population_locality"])
    g = src.csv("localities/ghsl_match.csv.gz", usecols=["id", "match", "ucdb_pop"])
    m = m.merge(g, on="id", how="left")
    m["S"] = np.where(m.match.isin(MATCHED), m.ucdb_pop, m.population_locality)
    m.loc[~(m.S > 0), "S"] = np.nan
    return m.set_index("id")


def classic_pct(src):
    """Per cent of the main analysis's mean crossing speed that the 1976 relation adds per tenfold population."""
    c = src.csv("crossings/reliable_crossings.csv.gz", usecols=["locality_id", "speed", "drive_hours"])
    c = c[~(c.drive_hours > DRIVE_LIMIT_HOURS)]
    g = src.csv("localities/ghsl_match.csv.gz").set_index("id")
    L = c.groupby("locality_id").speed.agg(["mean", "size"])
    L = L[(L["size"] >= LOCALITY_MINIMUM_CROSSINGS) & L.index.map(g.match).isin(MATCHED)]
    return 100 * CLASSIC / float(L["mean"].mean()), float(L["mean"].mean()), int(len(L))


# ----------------------------------------------------------------------------------------------- models
def ols(y, X, groups, fe=None):
    """Least squares with standard errors clustered by groups; fe: absorb fixed effects (within transformation)."""
    X = X.astype(float)
    y = pd.Series(y, index=X.index).astype(float)
    if fe is not None:
        fe = pd.Series(fe, index=X.index)
        y = y - y.groupby(fe).transform("mean")
        X = X - X.groupby(fe).transform("mean")
        X = X.loc[:, X.abs().max() > 1e-12]
    else:
        X = X.assign(const=1.0)
    A = X.to_numpy()
    XtXi = np.linalg.pinv(A.T @ A)
    b = XtXi @ (A.T @ y.to_numpy())
    e = y.to_numpy() - A @ b
    gs = pd.factorize(pd.Series(groups, index=X.index))[0]
    G = gs.max() + 1
    S = np.zeros((G, A.shape[1]))
    np.add.at(S, gs, A * e[:, None])
    n, p = A.shape
    V = XtXi @ (S.T @ S) @ XtXi * G / max(G - 1, 1) * (n - 1) / max(n - p, 1)
    return pd.Series(b, X.columns), pd.DataFrame(V, X.columns, X.columns), G


def mixed(d, X):
    """Maximum likelihood, random intercepts for country, locality and video (nested); X holds locality-level
    regressors. Standard errors from the numerical observed information."""
    keys = ["iso3", "locality_id", "video"]
    d = d.assign(**{f"x{k}": X[c].astype(float) for k, c in enumerate(X.columns)})
    xs = [f"x{k}" for k in range(X.shape[1])]
    v = d.groupby(keys).agg(n=("y", "size"), s=("y", "sum"), ss=("y", lambda z: (z ** 2).sum()),
                            **{x: (x, "first") for x in xs}).reset_index()
    li = pd.factorize(v.iso3.astype(str) + "|" + v.locality_id.astype(str))[0]
    l2c = pd.Series(pd.factorize(v.iso3)[0]).groupby(li).first().to_numpy()
    n, s, ss = v.n.to_numpy(float), v.s.to_numpy(), v.ss.to_numpy()
    Xv = np.column_stack([np.ones(len(v)), v[xs].to_numpy(float)])
    p = Xv.shape[1]

    def nll(q):
        te, tv, tl, tc = np.exp(q[p:])
        mu = Xv @ q[:p]
        sr = s - n * mu
        ssr = ss - 2 * mu * s + n * mu ** 2
        dd = te + n * tv
        a_, b_ = n / dd, sr / dd
        qq = (ssr - tv * sr ** 2 / dd) / te
        ld = (n - 1) * np.log(te) + np.log(dd)
        a_, b_, qq, ld = (np.bincount(li, w) for w in (a_, b_, qq, ld))
        f = 1 + tl * a_
        ld, qq, a_, b_ = ld + np.log(f), qq - tl * b_ ** 2 / f, a_ / f, b_ / f
        a_, b_, qq, ld = (np.bincount(l2c, w) for w in (a_, b_, qq, ld))
        f = 1 + tc * a_
        return 0.5 * np.sum(ld + np.log(f) + qq - tc * b_ ** 2 / f)

    m0 = s.sum() / n.sum()
    v0 = ss.sum() / n.sum() - m0 ** 2
    q0 = np.r_[m0, np.zeros(p - 1), np.log(v0 * np.array([.8, .05, .05, .05]))]
    r = optimize.minimize(nll, optimize.minimize(nll, q0, method="L-BFGS-B").x, method="BFGS")
    q, k = r.x, len(r.x)
    h = 1e-4 * np.maximum(1, np.abs(q))
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h[i], np.eye(k)[j] * h[j]
            H[i, j] = H[j, i] = (nll(q + ei + ej) - nll(q + ei - ej) - nll(q - ei + ej) + nll(q - ei - ej)) / (
                4 * h[i] * h[j])
    V = np.linalg.pinv(H)[1:p, 1:p]
    names = list(X.columns)
    return pd.Series(q[1:p], names), pd.DataFrame(V, names, names), int(len(np.unique(l2c)))


def localities_equal(d, X):
    """Localities with at least 10 rows, each weighted equally (least squares on locality means)."""
    d = d[d.groupby("locality_id").y.transform("size") >= 10]
    L = pd.concat([d[["locality_id", "iso3", "y"]], X.loc[d.index]], axis=1).groupby("locality_id").agg(
        {"iso3": "first", "y": "mean", **{c: "first" for c in X.columns}})
    return ols(L.y, L[X.columns], L.iso3)


# ----------------------------------------------------------------------------------------------- first stage
def label(lo, hi):
    def f(v):
        return "inf" if not np.isfinite(v) else (f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k")
    return f"[{f(lo)}, {f(hi)})"


def class_of(S, classes):
    out = pd.Series(index=S.index, dtype=object)
    for lo, hi in classes:
        out[(S >= lo) & (S < hi)] = label(lo, hi)
    return out


def meets(d):
    return (len(d) >= MINIMUM["pedestrians"] and d.locality_id.nunique() >= MINIMUM["localities"]
            and d.iso3.nunique() >= MINIMUM["countries"])


def fix_classes(valid, notes):
    classes = [(EDGES[i], EDGES[i + 1]) for i in range(len(EDGES) - 1)]
    while True:
        ref = classes.index(next(c for c in classes if c[0] <= REFERENCE[0] and c[1] >= REFERENCE[1]))
        failing = [i for i, (lo, hi) in enumerate(classes)
                   if i != ref and not meets(valid[(valid.S >= lo) & (valid.S < hi)])]
        if not failing:
            break
        i = max(failing, key=lambda k: abs(k - ref))
        j = i + 1 if i < ref else i - 1
        a, b = sorted([i, j])
        notes.append(f"class {label(*classes[i])} below the minimum: merged with {label(*classes[j])}")
        classes[a:b + 1] = [(classes[a][0], classes[b][1])]
    unsplit = list(classes)
    lo, hi = classes[0]
    if lo == 0 and hi > 1e3:
        below = valid[valid.S < 1e3]
        rest = valid[(valid.S >= 1e3) & (valid.S < hi)]
        if meets(below) and meets(rest):
            classes[0:1] = [(0, 1e3), (1e3, hi)]
            notes.append("settlements below 1,000 meet the minimum: shown as a class of their own")
        else:
            notes.append("settlements below 1,000 do not meet the minimum: not shown separately")
    ref_label = label(*next(c for c in classes if c[0] <= REFERENCE[0] and c[1] >= REFERENCE[1]))
    return classes, unsplit, ref_label


def load_stage1(src, P):
    """Valid step-frequency readings of the first stage with their segment's facts, and the segment table."""
    seg = src.csv(f"{FOLDER}/segments.csv.gz", dtype={"segment": str, "channel": str})
    v = src.csv(f"{FOLDER}/valid_tracks.csv.gz", dtype={"segment": str})
    seg["S"] = seg.locality_id.map(P.S)
    seg["iso3"] = seg.locality_id.map(P.iso3)
    seg = seg[seg.S.notna()].copy()
    t = v.merge(seg, on="segment", how="inner")
    t["video"] = t.segment.str.rsplit("_", n=2).str[0]
    t["frame_rate"] = t.segment.str.rsplit("_", n=1).str[1].astype(float)
    t["lS"] = np.log10(t.S)
    t["valid"] = True
    t["crosser"] = t.crosser.astype(bool)
    t["y"] = np.log(t.step_frequency_hz)
    return t, seg


def regressors(d, outcome, classes, ref_label):
    if outcome == "O1":
        c = class_of(d.S, classes)
        X = pd.get_dummies(c).astype(float)
        return d, X.drop(columns=[ref_label]) if ref_label in X else X
    if outcome == "O2":
        d = d[d.S < KNOT]
    elif outcome == "O3":
        d = d[d.S <= 3e6]
    if outcome in ("O2", "O3", "O4"):
        return d, pd.DataFrame({"log10_S": d.lS}, index=d.index)
    if outcome == "O6":
        k = np.log10(KNOT)
        return d, pd.DataFrame({"slope_below_50k": np.minimum(d.lS, k), "slope_above_50k": np.maximum(d.lS - k, 0)},
                               index=d.index)
    raise ValueError(outcome)


def covariates(d, population):
    C = pd.DataFrame({"log_median_box_height": np.log(d.median_box_height), "frame_rate": d.frame_rate,
                      "night": (d.time_of_day != 0).astype(float), "log_pedestrians_per_min":
                      np.log(d.pedestrians_per_min.where(d.pedestrians_per_min > 0)),
                      "upload_year": d.upload_year.where(d.upload_year > 0)}, index=d.index)
    if population == "all":
        C["box_rule_crosser"] = d.crosser.astype(float)
    return C


def fit(d, outcome, model, population, classes, ref_label):
    if model == "v_daytime":
        d = d[d.time_of_day == 0]
    d, X = regressors(d, outcome, classes, ref_label)
    terms = list(X.columns)
    if model == "iv_covariates":
        X = pd.concat([X, covariates(d, population)], axis=1)
        keep = X.notna().all(axis=1)
        d, X = d[keep], X[keep]
    if X.shape[1] == 0 or len(d) < 10 or d.iso3.nunique() < 3:
        raise ValueError("too few tracks or countries")
    if model == "i_mixed":
        b, V, G = mixed(d, X)
    elif model == "ii_localities_equal":
        b, V, G = localities_equal(d, X)
    elif model == "iii_within_countries":
        b, V, G = ols(d.y, X, d.iso3, fe=d.iso3)
    else:
        b, V, G = ols(d.y, X, d.iso3)
    return d, b, V, G, [t for t in terms if t in b.index]


def stage1_estimates(t, classes, ref_label, cp):
    pops = {"all": t, "other": t[~t.crosser], "crossers": t[t.crosser]}
    rows = []
    for pop, d in pops.items():
        for model in STAGE1_MODELS:
            for outcome in ("O1", "O2", "O3", "O4", "O6"):
                tag = "O5_" + outcome if model == "iii_within_countries" and outcome in ("O2", "O3", "O4") else outcome
                try:
                    dd, b, V, G, terms = fit(d, outcome, model, pop, classes, ref_label)
                except Exception as error:  # noqa: BLE001
                    rows.append({"population": pop, "model": model, "outcome": tag, "term": "", "note": str(error)})
                    continue
                if outcome == "O6" and {"slope_below_50k", "slope_above_50k"} <= set(b.index):
                    w = pd.Series(0.0, b.index)
                    w["slope_above_50k"], w["slope_below_50k"] = 1, -1
                    b = pd.concat([b, pd.Series({"difference_above_minus_below": w @ b})])
                    V.loc["difference_above_minus_below", "difference_above_minus_below"] = float(
                        w @ V.loc[w.index, w.index] @ w)
                    terms = terms + ["difference_above_minus_below"]
                for term in terms:
                    est, se = float(b[term]), float(np.sqrt(V.loc[term, term]))
                    r = {"population": pop, "model": model, "outcome": tag, "term": term, "estimate_log": est,
                         "se_log": se, "pct": pct(est), "pct_lo": pct(est - Z * se), "pct_hi": pct(est + Z * se),
                         "tracks": len(dd), "localities": int(dd.locality_id.nunique()),
                         "countries": int(dd.iso3.nunique()), "clusters": G}
                    if outcome in ("O2", "O3", "O4", "O6"):
                        for name, eps in ELASTICITIES.items():
                            for k in ("", "_lo", "_hi"):
                                r[f"share_1976_{name}{k}"] = 100 * r["pct" + k] * eps / cp
                    rows.append(r)
    return pd.DataFrame(rows)


def stage1_decision(R, t, ref_label, unsplit, cp):
    def get(model, outcome, term="log10_S"):
        x = R[(R.population == "all") & (R.model == model) & (R.outcome == outcome) & (R.term == term)]
        return x.iloc[0] if len(x) else None

    o2, o2w = get("primary", "O2"), get("iii_within_countries", "O5_O2")
    verdict = {}
    for name in ("between_crossers", "between_non_crossers"):
        up = o2[f"share_1976_{name}_hi"]
        verdict[f"rule1_upper_share_{name}"] = float(up)
        verdict[f"rule1_excluded_{name}"] = bool(up < 100)
        verdict[f"rule1_clearly_excluded_{name}"] = bool(up < 50)
    low_label = label(*unsplit[0]) if unsplit[0] == (0, 5e3) else None
    slower_slope = bool(o2.pct_lo > 0 and o2w is not None and o2w.pct_lo > 0)
    slower_class = False
    verdict["class_below_5000"] = {}
    if low_label:
        his = []
        for model in ("primary", "iii_within_countries"):
            _, b, V, _, _ = fit(t, "O1", model, "all", unsplit, ref_label)
            est, se = float(b[low_label]), float(np.sqrt(V.loc[low_label, low_label]))
            his.append(pct(est + Z * se))
            verdict["class_below_5000"][model] = (pct(est), pct(est - Z * se), pct(est + Z * se))
        slower_class = bool(max(his) < 0)
    verdict["rule2_slower_by_slope"] = slower_slope
    verdict["rule2_slower_by_class_below_5000"] = slower_class
    rule2 = slower_slope or slower_class
    rule1 = verdict["rule1_excluded_between_crossers"]
    if rule2:
        words = "Smaller settlements are slower (rule 2): pace levels off with size."
    elif rule1:
        words = "No relation down to villages (rule 3)"
        words += ("; the 1976 relation is clearly excluded below 50,000 with 3.40"
                  if verdict["rule1_clearly_excluded_between_crossers"]
                  else "; the 1976 relation is excluded below 50,000 with 3.40")
        if verdict["rule1_excluded_between_non_crossers"]:
            words += " and also with the conservative conversion 8.88"
            words += " (clearly)." if verdict["rule1_clearly_excluded_between_non_crossers"] else "."
        else:
            words += ", with 3.40 only (not with the conservative conversion 8.88)."
    else:
        words = "The result below 50,000 is inconclusive (rule 4)."
    verdict["rule"] = words
    det = DETECTABLE * o2.se_log
    verdict["detectable_O2_pct_per_tenfold"] = float(pct(det))
    for name, eps in ELASTICITIES.items():
        verdict[f"detectable_O2_share_1976_{name}"] = float(100 * pct(det) * eps / cp)
    return verdict


def stage1_valid_share(t, seg, classes):
    rows = []
    for lo, hi in classes:
        s = seg[(seg.S >= lo) & (seg.S < hi)]
        n_valid = int(((t.S >= lo) & (t.S < hi)).sum())
        person, riders = int(s.person_tracks.sum()), int(s.riders.sum())
        rows.append({"class": label(lo, hi), "person_tracks": person, "riders": riders, "valid": n_valid,
                     "valid_share": n_valid / person, "valid_share_without_riders": n_valid / max(person - riders, 1)})
    return pd.DataFrame(rows)


def stage1(src, P, notes):
    cp, vbar, nloc = classic_pct(src)
    t, seg = load_stage1(src, P)
    classes, unsplit, ref_label = fix_classes(t, notes)
    R = stage1_estimates(t, classes, ref_label, cp)
    verdict = stage1_decision(R, t, ref_label, unsplit, cp)
    share = stage1_valid_share(t, seg, classes)
    counts = {"valid_new": int((t["sample"] == "new").sum()), "valid_main": int((t["sample"] == "main").sum()),
              "localities_new": int(t[t["sample"] == "new"].locality_id.nunique()),
              "countries_new": int(t[t["sample"] == "new"].iso3.nunique()),
              "person_tracks": int(seg.person_tracks.sum())}
    return {"classic_pct": cp, "classic_mean_speed": vbar, "classic_localities": nloc, "classes":
            [label(*c) for c in classes], "class_edges": classes, "reference": ref_label, "estimates": R,
            "verdict": verdict, "valid_share": share, "counts": counts, "tracks": t, "segments": seg}


# ----------------------------------------------------------------------------------------------- second stage
def _video_channels(mapping):
    out = {}
    for r in mapping.itertuples():
        for v, c in zip(split_list(r.videos), split_list(r.channel)):
            out.setdefault(str(v), str(c))
    return out


def load_stage2(src, P, seg1):
    m = src.csv("localities/mapping.csv.gz", dtype=str, keep_default_na=False)
    vid_ch = _video_channels(m)
    hours = {v: h for v, (_, h) in drives(m).items()}
    locality = seg1.set_index("segment").locality_id

    def finish(d, sample):
        d = d.copy()
        d["S"] = d.locality_id.map(P.S)
        d["iso3"] = d.locality_id.map(P.iso3)
        d["channel"] = d.video.map(vid_ch).fillna(d.video)
        d["hours"] = d.video.map(hours)
        d = d[~(d.hours > DRIVE_LIMIT_HOURS) & d.S.notna() & (d.value > 0)]
        d["y"] = np.log(d.value)
        d["sample"] = sample
        return d[["segment", "video", "locality_id", "iso3", "channel", "S", "value", "y", "sample"]]

    c = src.csv(f"{FOLDER}/crossings.csv.gz", dtype={"track": str, "segment": str})
    c["locality_id"] = c.segment.map(locality)
    c["video"] = c.segment.str.rsplit("_", n=2).str[0]
    r = src.csv("crossings/reliable_crossings.csv.gz", dtype={"track": str, "video": str})
    a = src.csv("crossings/reliable_crossings_absolute_model.csv.gz", dtype={"track": str})
    r = r.merge(a[["segment", "track", "speed_absolute"]], on=["segment", "track"], how="left")
    out = {"crossing_speed": pd.concat([finish(c.assign(value=c.speed), "new"),
                                        finish(r.assign(value=r.speed), "main")]),
           "crossing_speed_absolute_model": pd.concat([finish(c.assign(value=c.speed_absolute), "new"),
                                                       finish(r.assign(value=r.speed_absolute), "main")])}
    tn = src.csv(f"{FOLDER}/tracks_v2.csv.gz", dtype={"track": str})
    tm = src.csv("step_frequency/tracks_v2.csv.gz", dtype={"track": str})
    for name, crosser in (("step_frequency_footpath", False), ("step_frequency_crossers", True)):
        parts = []
        for t, sample in ((tn, "new"), (tm, "main")):
            t = t[(t.crosser.astype(str).str.lower().isin(["true", "1"]) == crosser) & t["loc"].notna()].copy()
            t["locality_id"] = t["loc"].astype(int)
            t["segment"] = t.stem
            t["video"] = t.stem.str.rsplit("_", n=2).str[0]
            parts.append(finish(t.assign(value=t.cad_hz), sample))
        out[name] = pd.concat(parts)
    return out


def stage2_classes(d, notes, tag):
    cls = [list(c) for c in STAGE2_CLASSES]
    while True:
        short = None
        for i, (lo, hi, lab) in enumerate(cls):
            g = d[(d["sample"] == "new") & (d.S >= lo) & (d.S < hi)]
            if not (len(g) >= MINIMUM["pedestrians"] and g.locality_id.nunique() >= MINIMUM["localities"]
                    and g.iso3.nunique() >= MINIMUM["countries"]):
                short = i
                break
        if short is None or len(cls) == 1 or short + 1 >= len(cls):
            return [tuple(c) for c in cls]
        lo, hi, lab = cls[short]
        _, nhi, nlab = cls[short + 1]
        cls[short:short + 2] = [[lo, nhi, f"{lab}+{nlab}"]]
        notes.append(f"{tag}: class {lab} short of the minimum: merged towards the reference")


def stage2_rows(d, classes, ref):
    lo, hi = STAGE2_REFERENCES[ref]
    new = d[(d["sample"] == "new") & (d.S < 5e4)].copy()
    new["cls"] = None
    for clo, chi, lab in classes:
        new.loc[(new.S >= clo) & (new.S < chi), "cls"] = lab
    main = d[(d["sample"] == "main") & (d.S >= lo) & (d.S < hi)].copy()
    main["cls"] = "reference"
    return pd.concat([new, main], ignore_index=True)


def stage2_fit(d, X, model):
    if model == "primary":
        return ols(d.y, X, d.iso3)
    if model == "within_countries":
        return ols(d.y, X, d.iso3, fe=d.iso3)
    if model == "within_channel":
        return ols(d.y, X, d.iso3, fe=d.channel)
    if model == "mixed":
        return mixed(d, X)
    if model == "localities_equal":
        return localities_equal(d, X)
    raise ValueError(model)


def stage2_estimates(data, k, notes):
    """Outcomes S1 and S2 of the second stage for every measure and reference, and decision rules (a) to (c)."""
    rows, counts = [], []
    for tag, d in data.items():
        classes = stage2_classes(d, notes, tag)
        for ref in STAGE2_REFERENCES:
            s = stage2_rows(d, classes, ref)
            X1 = pd.get_dummies(s.cls).astype(float).drop(columns=["reference"])
            X2 = pd.DataFrame({"log10_S": np.log10(s.S)}, index=s.index)
            for model in STAGE2_MODELS:
                for outcome, X in (("S1", X1), ("S2", X2)):
                    b, V, G = stage2_fit(s, X, model)
                    for term in X.columns:
                        se = float(np.sqrt(V.loc[term, term]))
                        rows.append({"measure": tag, "reference": ref, "outcome": outcome, "model": model,
                                     "term": term, "pct": pct(b[term]), "pct_lo": pct(b[term] - Z * se),
                                     "pct_hi": pct(b[term] + Z * se), "n": int(len(s)), "clusters": int(G)})
            g = s.groupby("cls").agg(n=("y", "size"), localities=("locality_id", "nunique"),
                                     countries=("iso3", "nunique"), mean=("value", "mean"))
            counts.append(g.reset_index().assign(measure=tag, reference=ref))
    R = pd.DataFrame(rows)
    cs = R.measure == "crossing_speed"
    for c in ("pct", "pct_lo", "pct_hi"):
        R[c + "_div_K"] = np.where(cs, R[c] / k, np.nan)

    def get(model):
        x = R[cs & (R.reference == "1M-5M") & (R.outcome == "S1") & (R.model == model) & (R.term == "<5k")]
        return x.iloc[0] if len(x) else None

    pooled, within = get("primary"), get("within_countries")
    a = pooled is not None and within is not None and pooled.pct_hi < 0 and within.pct_hi < 0
    b = pooled is not None and pooled.pct_lo_div_K > -2
    rule = ("(a) confirms the village drop" if a else
            "(b) contradicts the village drop" if b else "(c) inconclusive")
    return R, pd.concat(counts, ignore_index=True), rule, pooled, within


def stage2(src, P, seg1, k, notes):
    data = load_stage2(src, P, seg1)
    R, counts, rule, pooled, within = stage2_estimates(data, k, notes)
    rc = src.csv(f"{FOLDER}/rule_counts.csv.gz", dtype={"segment": str})
    rc["S"] = rc.segment.map(seg1.set_index("segment").locality_id).map(P.S)
    crossings = src.csv(f"{FOLDER}/crossings.csv.gz", dtype={"segment": str}).groupby("segment").size()
    rc["valid_speed"] = crossings.reindex(rc.segment).fillna(0).to_numpy()
    desc = []
    for lo, hi, lab in STAGE2_CLASSES:
        g = rc[(rc.S >= lo) & (rc.S < hi)]
        desc.append({"class": lab, "box_rule_crossers": int(g.box_rule.sum()),
                     "road_rule_picks": int(g.road_rule.sum()),
                     "picked_share": float(g.both.sum() / max(g.box_rule.sum(), 1)),
                     "valid_speed_share": float(g.valid_speed.sum() / max(g.road_rule.sum(), 1))})
    return {"estimates": R, "counts": counts, "rule": rule, "K": k,
            "pooled": pooled, "within": within, "descriptive": pd.DataFrame(desc), "data": data,
            "totals": {"box_rule_crossers": int(rc.box_rule.sum()), "road_rule_picks": int(rc.road_rule.sum()),
                       "both": int(rc.both.sum()), "segments": int(len(rc))}}


# ----------------------------------------------------------------------------------------------- exploratory
def exploratory(t, P, cp):
    """Analyses defined after the first stage's results (exploratory): the contrast of villages (S < 5,000) and towns
    (5,000 to 50,000) with cities (S >= 200,000), by continent, with covariates and within channels; the country sign
    test; and locality means by deciles of settlement size."""
    v = t.copy()
    v["grp"] = pd.cut(v.S, [0, 5e3, 5e4, 2e5, np.inf], right=False, labels=["village", "town", "mid", "city"])
    v["continent"] = v.locality_id.map(P.continent)

    def contrast(d, fe=None, extra=None, cluster="iso3"):
        d = d[d[cluster].notna() & (d[fe].notna() if fe else True)]
        X = pd.DataFrame({k: (d.grp == k).astype(float) for k in ("village", "town", "mid")}, index=d.index)
        if extra is not None:
            X = pd.concat([X, extra.loc[d.index]], axis=1)
            ok = X.notna().all(axis=1)
            d, X = d[ok], X[ok]
        X = X.loc[:, X.abs().sum() > 0]
        b, V, G = ols(d.y, X, d[cluster], fe=None if fe is None else d[fe])
        return {k: (pct(b[k]), pct(b[k] - Z * np.sqrt(V.loc[k, k])), pct(b[k] + Z * np.sqrt(V.loc[k, k])))
                for k in ("village", "town") if k in b.index}, len(d), G

    out = {"continent": {}}
    for name, d in v.groupby("continent"):
        if d.grp.eq("village").sum() >= 30 and d.grp.eq("city").sum() >= 30:
            out["continent"][name] = {"pooled": contrast(d)[0], "within": contrast(d, fe="iso3")[0]}
    cty = v[v.grp.isin(["village", "city"])].groupby(["iso3", "grp"], observed=True).y.agg(["mean", "size"]).unstack()
    cty = cty[(cty[("size", "village")] >= 30) & (cty[("size", "city")] >= 30)]
    diff = cty[("mean", "village")] - cty[("mean", "city")]
    slower, faster = int((diff < 0).sum()), int((diff > 0).sum())
    out["sign_test"] = {"countries": int(len(diff)), "slower": slower, "faster": faster,
                        "p": float(stats.binomtest(slower, slower + faster, 0.5).pvalue) if slower + faster else 1.0}
    cov = pd.DataFrame({"log_pedestrians_per_min": np.log(v.pedestrians_per_min.where(v.pedestrians_per_min > 0)),
                        "night": (v.time_of_day != 0).astype(float),
                        "log_median_box_height": np.log(v.median_box_height),
                        "segment_rider_share": v.riders / v.person_tracks,
                        "upload_year": v.upload_year.where(v.upload_year > 0).astype(float)}, index=v.index)
    out["pooled"] = contrast(v)[0]
    out["covariates"] = contrast(v, extra=cov)[0]
    out["covariates_within"] = contrast(v, fe="iso3", extra=cov)[0]
    out["within_channel"] = contrast(v, fe="channel", cluster="channel")[0]
    both = v.groupby("channel").grp.agg(lambda g: {"village", "city"} <= set(g))
    out["channels_both"] = int(both.sum())
    L = v.groupby("locality_id").agg(y=("y", "mean"), n=("y", "size"), S=("S", "first"))
    L = L[L.n >= 10].copy()
    L["lS"] = np.log10(L.S)
    yref = L[(L.S >= 1e6) & (L.S < 5e6)].y.mean()
    L["dec"] = pd.qcut(L.lS, 10, labels=False)
    dec = []
    for k, g in L.groupby("dec"):
        e, se = g.y.mean() - yref, g.y.std(ddof=1) / np.sqrt(len(g))
        dec.append({"decile": int(k) + 1, "S_median": float(10 ** g.lS.median()), "localities": int(len(g)),
                    "pct": pct(e), "pct_lo": pct(e - Z * se), "pct_hi": pct(e + Z * se)})
    out["deciles"] = pd.DataFrame(dec)
    return out


# ----------------------------------------------------------------------------------------------- figure data
def figure_data(src, s1, s2, k):
    """Pace against settlement size, % relative to 1 to 5 million: step frequency of all valid walkers by size class
    (box files, primary model); crossing speed as measured and divided by K (video windows of the added localities
    below 50,000, main sample above, same model; column sample: new or main); the places of the 1976 study relative to
    their places of 1 to 5 million; and the 1976 relation."""
    rows = []
    R = s1["estimates"]
    t = s1["tracks"]
    for lo, hi in s1["class_edges"]:
        lab = label(lo, hi)
        d = t[(t.S >= lo) & (t.S < hi)]
        x = R[(R.population == "all") & (R.model == "primary") & (R.outcome == "O1") & (R.term == lab)]
        est = (0.0, 0.0, 0.0) if lab == s1["reference"] else tuple(x.iloc[0][["pct", "pct_lo", "pct_hi"]])
        rows.append({"series": "step_frequency_all_walkers", "class": lab, "sample": "both",
                     "S_median": float(d.S.median()),
                     "pct": est[0], "pct_lo": est[1], "pct_hi": est[2], "n": int(len(d)),
                     "localities": int(d.locality_id.nunique()), "countries": int(d.iso3.nunique())})
    d = s2["data"]["crossing_speed"]
    new = d[(d["sample"] == "new") & (d.S < 5e4)].copy()
    main = d[d["sample"] == "main"].copy()
    new["cls"] = None
    for lo, hi, lab in STAGE2_CLASSES:
        new.loc[(new.S >= lo) & (new.S < hi), "cls"] = lab
    main["cls"] = None
    for lo, hi in [(5e4, 2e5), (2e5, 1e6), (1e6, 5e6), (5e6, np.inf)]:
        main.loc[(main.S >= lo) & (main.S < hi), "cls"] = "reference" if lo == 1e6 else label(lo, hi)
    s = pd.concat([new, main[main.cls.notna()]], ignore_index=True)
    X = pd.get_dummies(s.cls).astype(float).drop(columns=["reference"])
    b, V, _ = ols(s.y, X, s.iso3)
    for lab, g in s.groupby("cls"):
        if lab == "reference":
            est = (0.0, 0.0, 0.0)
        else:
            se = float(np.sqrt(V.loc[lab, lab]))
            est = (pct(b[lab]), pct(b[lab] - Z * se), pct(b[lab] + Z * se))
        for series, scale in (("crossing_speed_divided_by_K", k), ("crossing_speed_measured", 1.0)):
            rows.append({"series": series, "class": "[1M, 5M)" if lab == "reference" else lab,
                         "sample": g["sample"].iloc[0], "S_median": float(g.S.median()), "pct": est[0] / scale,
                         "pct_lo": est[1] / scale, "pct_hi": est[2] / scale, "n": int(len(g)),
                         "localities": int(g.locality_id.nunique()), "countries": int(g.iso3.nunique())})
    B = src.csv("field/bornstein_1976.csv", comment="#")
    bref = B[(B.population >= 1e6) & (B.population < 5e6)].speed_m_per_min.mean()
    for r in B.itertuples():
        rows.append({"series": "places_1976", "class": r.place, "sample": "1976", "S_median": float(r.population),
                     "pct": 100 * (r.speed_m_per_min / bref - 1), "pct_lo": np.nan, "pct_hi": np.nan, "n": int(r.n),
                     "localities": 1, "countries": 1})
    centre = np.sqrt(REFERENCE[0] * REFERENCE[1])
    for S in np.logspace(2, 7.5, 12):
        rows.append({"series": "relation_1976", "class": "", "sample": "1976", "S_median": float(S),
                     "pct": s1["classic_pct"] * (np.log10(S) - np.log10(centre)), "pct_lo": np.nan, "pct_hi": np.nan,
                     "n": 0, "localities": 0, "countries": 0})
    return pd.DataFrame(rows)


def small_settlement_results(src, checks):
    """Everything of both stages, the exploratory analyses and the figure data; checks: the run's Checks."""
    P = places(src)
    notes = []
    s1 = stage1(src, P, notes)
    k = float(src.json("lidar/conversion_constants.json")["constants"]["common"]["value"])
    s2 = stage2(src, P, s1["segments"], k, notes)
    ex = exploratory(s1["tracks"], P, s1["classic_pct"])
    from utils.city_size.settlement_shape import shape_results     # exploratory, after both protocols (imports this)
    shape = shape_results(s1["tracks"], s2["data"], P)
    from utils.city_size.worldpop_traffic import measure_checks, traffic_results, worldpop_results   # exploratory
    sets = {"step_frequency": s1["tracks"].reset_index(drop=True),
            "crossing_speed": s2["data"]["crossing_speed"].reset_index(drop=True)}
    wp = src.csv("localities/worldpop_radius.csv.gz").set_index("id")
    worldpop = {"checks": measure_checks(wp, P), "results": worldpop_results(sets, wp),
                "source": src.label("localities/worldpop_radius.csv.gz")}
    traffic = traffic_results(sets, src.csv(f"{FOLDER}/traffic.csv.gz"), shape)
    traffic["source"] = src.label(f"{FOLDER}/traffic.csv.gz")
    fig = figure_data(src, s1, s2, k)
    stored = src.json(f"{FOLDER}/checks.json")
    label_ = src.label(f"{FOLDER}/checks.json")
    checks("small settlements: segments whose box-rule crossers differ, video windows against box files",
           stored["same_box_rule_crossers"]["different"], 0, 0, label_)
    checks("small settlements: reproduction, valid speeds within 0.01 m/s of the stored ones (share)",
           stored["reproduction"]["stored_exact"]["speed_share_within_0.01"], 1, 0, label_)
    checks("small settlements: reproduction, same validity of picks in both runs (share)",
           stored["reproduction"]["stored_exact"]["validity_same_share"], 1, 0, label_)
    E = s2["estimates"]
    f = fig[(fig.series == "crossing_speed_divided_by_K") & (fig["class"] == "<5k")].iloc[0]
    e = E[(E.measure == "crossing_speed") & (E.reference == "1M-5M") & (E.outcome == "S1") & (E.model == "primary")
          & (E.term == "<5k")].iloc[0]
    checks("small settlements: figure, crossing speed below 5,000 divided by K = protocol estimate", f.pct,
           e.pct_div_K, 1e-9, "utils/city_size/small_settlements.py")
    picks = len(src.csv(f"{FOLDER}/crossings.csv.gz"))
    checks("small settlements: crossings with a valid speed = share of road-rule picks by class", picks,
           float((s2["descriptive"].valid_speed_share * s2["descriptive"].road_rule_picks).sum()), 1e-6,
           src.label(f"{FOLDER}/rule_counts.csv.gz"))
    return {"stage1": s1, "stage2": s2, "exploratory": ex, "figure": fig, "checks": stored, "notes": notes,
            "smod": SMOD_NOTE, "shape": shape, "worldpop": worldpop, "traffic": traffic}

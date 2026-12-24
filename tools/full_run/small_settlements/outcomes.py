"""Outcomes of the small-settlement extension, as fixed in docs/protocol_small_settlements.md: settlement size S, size
classes with the merge rule, the primary model and checks (i) to (vi), outcomes O1 to O7, slopes as shares of the 1976
relation with three conversions, the four decision rules, the smallest detectable slope and the share of valid
readings by class.

    python -m tools.full_run.small_settlements.outcomes --tracks TABLE --mapping MAPPING --out PREFIX
        [--smod FILE] [--synthetic SEED [--plant ELASTICITY]]

TABLE: the per-track table of box_pass merge for the new localities and the main sample together. MAPPING: the CROWD
mapping of 28 October 2026. --smod: degree of urbanisation per locality (smod_classes.py); without it check (vi) and
O7 are reported as not available. Writes PREFIX.json (values, decisions, classes, share of valid readings)
and PREFIX.csv (every estimate) and prints every value with a descriptive name.

--synthetic SEED replaces the step frequency of every valid track of the new localities by a draw (seeded) from the
valid step frequencies of the main sample, so that the script can be tested without looking at the new values;
--plant ELASTICITY then adds to every valid track the 1976 relation converted to step frequency with that elasticity,
which the script should recover.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

REPO = Path(__file__).resolve().parents[3]
STORED = REPO / "results" / "full_run"
LN10 = np.log(10)
FT = 0.3048
CLASSIC_FTS = 0.86                 # ft/s per tenfold population, Bornstein and Bornstein 1976
CLASSIC = CLASSIC_FTS * FT         # m/s per tenfold population
DRIVE_LIMIT_HOURS = 4.5            # as in the main analysis: crossings of longer drives are left out
LOCALITY_MINIMUM_CROSSINGS = 50    # as in the main analysis's locality table
ELASTICITIES = {"within_persons": 2.17, "between_crossers": 3.40, "between_non_crossers": 8.88}
DETECTABLE = 2.80                  # standard errors: slope found with 80 % power at the two-sided 5 % level
EDGES = [0, 5e3, 2e4, 5e4, 2e5, 1e6, 5e6, np.inf]
REFERENCE = (1e6, 5e6)
MINIMUM = {"pedestrians": 200, "localities": 20, "countries": 5}
KNOT = 5e4
MATCHED = ("contains", "nearest_within_10km")
Z = stats.norm.ppf(0.975)


# ----------------------------------------------------------------------------------------------- data
def classic_pct():
    """Per cent of the main analysis's mean crossing speed that the 1976 relation adds per tenfold population: the
    mean of the locality means of the localities with at least 50 reliable crossings (drives up to 4.5 h) that lie
    in an urban centre, as in the main analysis."""
    c = pd.read_csv(STORED / "crossings" / "reliable_crossings.csv.gz",
                    usecols=["locality_id", "speed", "drive_hours"])
    c = c[~(c.drive_hours > DRIVE_LIMIT_HOURS)]
    g = pd.read_csv(STORED / "localities" / "ghsl_match.csv.gz").set_index("id")
    L = c.groupby("locality_id").speed.agg(["mean", "size"])
    L = L[(L["size"] >= LOCALITY_MINIMUM_CROSSINGS) & L.index.map(g.match).isin(MATCHED)]
    return 100 * CLASSIC / float(L["mean"].mean()), float(L["mean"].mean()), int(len(L))


def settlement_size(mapping_path):
    m = pd.read_csv(mapping_path, usecols=["id", "iso3", "population_locality"])
    g = pd.read_csv(STORED / "localities" / "ghsl_match.csv.gz", usecols=["id", "match", "ucdb_pop"])
    m = m.merge(g, on="id", how="left")
    m["S"] = np.where(m.match.isin(MATCHED), m.ucdb_pop, m.population_locality)
    m.loc[~(m.S > 0), "S"] = np.nan          # no positive population: left out
    return m.set_index("id")


def load(args, log):
    t = pd.read_csv(args.tracks, dtype={"segment": str, "video": str, "iso3": str})
    places = settlement_size(args.mapping)
    t["S"] = t.locality_id.map(places.S)
    t["iso3"] = t.locality_id.map(places.iso3)
    out = t.S.isna()
    log("person tracks without a positive settlement size (left out)", int(out.sum()))
    t = t[~out].copy()
    t["lS"] = np.log10(t.S)
    t["valid"] = t.valid.astype(bool)
    t["crosser"] = t.box_rule_crosser.astype(bool)
    if args.synthetic is not None:
        rng = np.random.default_rng(args.synthetic)
        pool = t.loc[(t["sample"] == "main") & t.valid, "step_frequency_hz"].to_numpy()
        new = (t["sample"] == "new") & t.valid
        t.loc[new, "step_frequency_hz"] = rng.choice(pool, int(new.sum()), replace=True)
        log("synthetic test: step frequencies of new valid tracks replaced by draws from the main sample, seed",
            args.synthetic)
        if args.plant:
            pct_f = args.classic_pct / args.plant
            b = np.log1p(pct_f / 100)
            t.loc[t.valid, "step_frequency_hz"] *= np.exp(b * (t.loc[t.valid, "lS"] - np.log10(REFERENCE[0])))
            log(f"synthetic test: planted slope (1976 relation with elasticity {args.plant}), % per tenfold", pct_f)
    if args.smod:
        sm = pd.read_csv(args.smod).set_index("id")
        t["smod"] = t.locality_id.map(sm.smod_group)
    t["y"] = np.log(t.step_frequency_hz)
    return t


# ----------------------------------------------------------------------------------------------- classes
def class_of(S, classes):
    out = pd.Series(index=S.index, dtype=object)
    for lo, hi in classes:
        out[(S >= lo) & (S < hi)] = label(lo, hi)
    return out


def label(lo, hi):
    def f(v):
        return "inf" if not np.isfinite(v) else (f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k")
    return f"[{f(lo)}, {f(hi)})"


def meets(d):
    return (len(d) >= MINIMUM["pedestrians"] and d.locality_id.nunique() >= MINIMUM["localities"]
            and d.iso3.nunique() >= MINIMUM["countries"])


def fix_classes(valid, log):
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
        log(f"class {label(*classes[i])} below the minimum: merged with {label(*classes[j])}", "")
        classes[a:b + 1] = [(classes[a][0], classes[b][1])]
    unsplit = list(classes)
    lo, hi = classes[0]
    if lo == 0 and hi > 1e3:
        below = valid[valid.S < 1e3]
        rest = valid[(valid.S >= 1e3) & (valid.S < hi)]
        if meets(below) and meets(rest):
            classes[0:1] = [(0, 1e3), (1e3, hi)]
            log("settlements below 1,000 meet the minimum: shown as a class of their own", "")
        else:
            log("settlements below 1,000 do not meet the minimum: not shown separately", "")
    ref_label = label(*next(c for c in classes if c[0] <= REFERENCE[0] and c[1] >= REFERENCE[1]))
    return classes, unsplit, ref_label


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


# ----------------------------------------------------------------------------------------------- outcomes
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
    if outcome == "O7":
        d = d[d.smod.isin(["rural", "towns_suburbs", "urban_centre"])]
        X = pd.get_dummies(d.smod).astype(float)
        return d, X.drop(columns=["urban_centre"])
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
        d = d[d.groupby("locality_id").y.transform("size") >= 10]
        X = X.loc[d.index]
        L = pd.concat([d[["locality_id", "iso3", "y"]], X], axis=1).groupby("locality_id").agg(
            {"iso3": "first", "y": "mean", **{c: "first" for c in X.columns}})
        b, V, G = ols(L.y, L[X.columns], L.iso3)
    elif model in ("iii_within_countries",):
        b, V, G = ols(d.y, X, d.iso3, fe=d.iso3)
    else:
        b, V, G = ols(d.y, X, d.iso3)
    return d, b, V, G, [t for t in terms if t in b.index]


def pct(v):
    return 100 * (np.exp(v) - 1)


def run_all(t, classes, ref_label, cp, smod, log):
    pops = {"all": t[t.valid], "other": t[t.valid & ~t.crosser], "crossers": t[t.valid & t.crosser]}
    models = ["primary", "i_mixed", "ii_localities_equal", "iii_within_countries", "iv_covariates", "v_daytime"]
    rows = []
    for pop, d in pops.items():
        for model in models:
            with_o7 = smod and model in ("primary", "iii_within_countries")
            outs = ["O1", "O2", "O3", "O4", "O6"] + (["O7"] if with_o7 else [])
            for outcome in outs:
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
                    dname = "difference_above_minus_below"
                    V.loc[dname, dname] = float(w @ V.loc[w.index, w.index] @ w)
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
                    log(f"{pop} | {model} | {tag} | {term}: % per tenfold or difference from reference",
                        f"{r['pct']:+.2f} [{r['pct_lo']:+.2f}, {r['pct_hi']:+.2f}] (tracks {r['tracks']}, "
                        f"localities {r['localities']}, countries {r['countries']})")
    return pd.DataFrame(rows)


def decide(R, t, ref_label, unsplit, cp, log):
    def get(model, outcome, term="log10_S"):
        x = R[(R.population == "all") & (R.model == model) & (R.outcome == outcome) & (R.term == term)]
        return x.iloc[0] if len(x) else None

    o2, o2w = get("primary", "O2"), get("iii_within_countries", "O5_O2")
    verdict = {}
    if o2 is None:
        verdict["rule"] = "O2 could not be estimated: the result below 50,000 is inconclusive"
        return verdict
    for name in ("between_crossers", "between_non_crossers"):
        up = o2[f"share_1976_{name}_hi"]
        verdict[f"rule1_upper_share_{name}"] = float(up)
        verdict[f"rule1_excluded_{name}"] = bool(up < 100)
        verdict[f"rule1_clearly_excluded_{name}"] = bool(up < 50)
    # the class below 5,000 (before any split of the settlements below 1,000), pooled and within countries
    low_label = label(*unsplit[0]) if unsplit[0] == (0, 5e3) else None
    slower_slope = bool(o2.pct_lo > 0 and o2w is not None and o2w.pct_lo > 0)
    slower_class = False
    if low_label:
        d = t[t.valid]
        his = []
        for model in ("primary", "iii_within_countries"):
            dd, b, V, G, terms = fit(d, "O1", model, "all", unsplit, ref_label)
            est, se = float(b[low_label]), float(np.sqrt(V.loc[low_label, low_label]))
            his.append(pct(est + Z * se))
            log(f"decision | class below 5,000 | {model}: % difference from reference",
                f"{pct(est):+.2f} [{pct(est - Z * se):+.2f}, {pct(est + Z * se):+.2f}]")
        slower_class = bool(max(his) < 0)
    verdict["rule2_slower_by_slope"] = slower_slope
    verdict["rule2_slower_by_class_below_5000"] = slower_class if low_label else "not applicable (class merged)"
    rule2 = slower_slope or bool(slower_class)
    rule1 = verdict["rule1_excluded_between_crossers"]
    if rule2:
        words = "Smaller settlements are slower (rule 2): pace levels off with size."
    elif rule1:
        words = "No relation down to villages (rule 3)"
        if verdict["rule1_clearly_excluded_between_crossers"]:
            words += "; the 1976 relation is clearly excluded below 50,000 with 3.40"
        else:
            words += "; the 1976 relation is excluded below 50,000 with 3.40"
        if verdict["rule1_excluded_between_non_crossers"]:
            words += " and also with the conservative conversion 8.88"
            if verdict["rule1_clearly_excluded_between_non_crossers"]:
                words += " (clearly)"
            words += "."
        else:
            words += ", with 3.40 only (not with the conservative conversion 8.88)."
    else:
        words = "The result below 50,000 is inconclusive (rule 4)."
    verdict["rule"] = words
    det = DETECTABLE * o2.se_log
    verdict["detectable_O2_pct_per_tenfold"] = float(pct(det))
    for name, eps in ELASTICITIES.items():
        verdict[f"detectable_O2_share_1976_{name}"] = float(100 * pct(det) * eps / cp)
    for k, v in verdict.items():
        log(f"decision | {k}", v)
    return verdict


def valid_share(t, classes, log):
    c = class_of(t.S, classes)
    rows = []
    for name, g in t.groupby(c, sort=False):
        rows.append({"class": name, "person_tracks": len(g), "riders": int(g.rider.sum()),
                     "valid": int(g.valid.sum()), "valid_share": float(g.valid.mean()),
                     "valid_share_without_riders": float(g.valid.sum() / max((~g.rider.astype(bool)).sum(), 1))})
    out = pd.DataFrame(rows)
    out["order"] = out["class"].map({label(*c): i for i, c in enumerate(classes)})
    out = out.sort_values("order").drop(columns="order")
    for r in out.itertuples():
        log(f"share of valid readings | {r[1]}", f"{r.valid} of {r.person_tracks} ({100 * r.valid_share:.1f} %; "
            f"{100 * r.valid_share_without_riders:.1f} % without riders)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smod")
    ap.add_argument("--synthetic", type=int)
    ap.add_argument("--plant", type=float)
    args = ap.parse_args()
    values = {}

    def log(name, value):
        values[name] = value
        print(f"{name}: {value}", flush=True)

    cp, vbar, nloc = classic_pct()
    args.classic_pct = cp
    log("1976 relation, % of the main analysis's mean crossing speed per tenfold population", round(cp, 3))
    log("mean crossing speed of the main analysis's localities (m/s) and their number", f"{vbar:.4f}, {nloc}")
    t = load(args, log)
    valid = t[t.valid]
    log("valid tracks (new localities, main sample)",
        f"{int((valid['sample'] == 'new').sum())}, {int((valid['sample'] == 'main').sum())}")
    classes, unsplit, ref_label = fix_classes(valid, log)
    log("size classes", [label(*c) for c in classes])
    log("reference class", ref_label)
    share = valid_share(t, classes, log)
    R = run_all(t, classes, ref_label, cp, bool(args.smod), log)
    if not args.smod:
        log("check (vi) and O7", "not available: no degree-of-urbanisation table (added later and marked as such)")
    verdict = decide(R, t, ref_label, unsplit, cp, log)
    R.to_csv(args.out + ".csv", index=False, float_format="%.6g")
    Path(args.out + ".json").write_text(json.dumps({"values": values, "decision": verdict, "classes":
                                                    [label(*c) for c in classes],
                                                    "valid_share": share.to_dict("records")}, indent=1, default=str))


if __name__ == "__main__":
    main()

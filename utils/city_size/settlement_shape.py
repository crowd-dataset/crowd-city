"""Shape of the relation between pace and settlement size (exploratory, defined after both protocols' results).

On the combined sample (localities added below 50,000 plus the main sample): step frequency of all valid walkers (box
files) and crossing speed (video windows below 50,000, main sample above), each as log values against log10 settlement
size S, with country fixed effects and country-clustered inference. Four shapes are compared:
  linear     log pace = b log10 S
  quadratic  log pace = b1 (log10 S - 4.5) + b2 (log10 S - 4.5)^2
  broken     a broken stick, slopes below and above a breakpoint k that is estimated (profile over a grid)
  step       a step at a threshold k that is estimated (flat on each side)
by leave-one-country-out cross-validation (each left-out country's deviations from its own mean are predicted from the
others' fit; breakpoints chosen again in each fit) and AIC. Everything per pedestrian and with localities weighted
equally (locality means of localities with at least 10 readings). All fits use per-country centred cross-products, so
the profile, the bootstrap over countries and the cross-validation are exact and fast.
"""
import numpy as np
import pandas as pd
from scipy import stats

from utils.city_size.small_settlements import MATCHED, Z, localities_equal, mixed, ols, pct

CENTRE = 4.5                      # centre of log10 S for the quadratic
GRID = np.round(np.arange(2.8, 6.81, 0.05), 2)     # candidate breakpoints and thresholds, log10 S
MIN_SIDE = 0.05                   # each side of a breakpoint holds at least this share of the localities
BOOT = 400
SEED = 20261224
MODELS = ("linear", "quadratic", "broken", "step")
PARAMETERS = {"linear": 1, "quadratic": 2, "broken": 3, "step": 2}     # slopes, plus the estimated k
LOCALITY_MINIMUM = 10
VILLAGE = 5e3
CLASS_EDGES = [0, 5e3, 5e4, 2e5, 1e6, 5e6, np.inf]
REFERENCE_CLASS = 4               # [1M, 5M)


def basis(model, x, k=None):
    """Columns of the model at log10 S = x (k: breakpoint or threshold, log10 S)."""
    if model == "linear":
        return np.column_stack([x])
    if model == "quadratic":
        return np.column_stack([x - CENTRE, (x - CENTRE) ** 2])
    if model == "broken":
        return np.column_stack([np.minimum(x, k), np.maximum(x - k, 0)])
    if model == "step":
        return np.column_stack([(x >= k).astype(float)])
    raise ValueError(model)


def moments(B, y, codes, G):
    """Per-country centred cross-products of [B, y]: array G x m x m."""
    A = np.column_stack([B, y])
    m = A.shape[1]
    n = np.bincount(codes, minlength=G).astype(float)
    s = np.stack([np.bincount(codes, A[:, i], minlength=G) for i in range(m)], axis=1)
    M = np.empty((G, m, m))
    for i in range(m):
        for j in range(i, m):
            M[:, i, j] = M[:, j, i] = np.bincount(codes, A[:, i] * A[:, j], minlength=G)
    with np.errstate(invalid="ignore", divide="ignore"):
        M -= np.where(n[:, None, None] > 0, s[:, :, None] * s[:, None, :] / n[:, None, None], 0)
    return M


def solve(M):
    """Coefficients and residual sum of squares from summed moments (... x m x m)."""
    XX, Xy, yy = M[..., :-1, :-1], M[..., :-1, -1], M[..., -1, -1]
    b = np.linalg.solve(XX + 1e-12 * np.eye(XX.shape[-1]), Xy[..., None])[..., 0]
    return b, yy - np.einsum("...i,...i->...", b, Xy)


class Shape:
    """Profiles, bootstrap and cross-validation of the four shapes for one data set (columns y, lS, iso3)."""

    def __init__(self, d):
        self.d = d
        self.codes, self.countries = pd.factorize(d.iso3)
        self.G, self.n = len(self.countries), len(d)
        x = d.lS.to_numpy(float)
        y = d.y.to_numpy(float)
        lo, hi = np.quantile(d.groupby("locality_id").lS.first(), [MIN_SIDE, 1 - MIN_SIDE])
        self.grid = GRID[(GRID > lo) & (GRID < hi)]
        self.M = {}
        for model in MODELS:
            ks = self.grid if model in ("broken", "step") else [None]
            self.M[model] = np.stack([moments(basis(model, x, k), y, self.codes, self.G) for k in ks])  # K x G x m x m
        self.null = float(sum(self.M["linear"][0, :, -1, -1]))

    def profile(self, model, w=None):
        M = self.M[model].sum(axis=1) if w is None else np.tensordot(w, self.M[model], axes=([0], [1]))
        return solve(M)[1]

    def best(self, model):
        ssr = self.profile(model)
        i = int(np.argmin(ssr))
        out = {"ssr": float(ssr[i]), "k": float(self.grid[i]) if len(ssr) > 1 else np.nan,
               "aic": self.n * np.log(ssr[i] / self.n) + 2 * PARAMETERS[model]}
        if len(ssr) > 1:
            lr = self.n * np.log(ssr / ssr[i])
            inside = self.grid[lr <= stats.chi2.ppf(0.95, 1)]
            out["k_lr"] = (float(inside.min()), float(inside.max()))
            rng = np.random.default_rng(SEED)
            ks = []
            for _ in range(BOOT):
                w = np.bincount(rng.integers(0, self.G, self.G), minlength=self.G).astype(float)
                ks.append(self.grid[int(np.argmin(self.profile(model, w)))])
            out["k_boot"] = tuple(float(q) for q in np.percentile(ks, [2.5, 97.5]))
        return out

    def cross_validation(self, model):
        """Leave one country out: squared error of the left-out country's within-country deviations."""
        M = self.M[model]                              # K x G x m x m
        train = M.sum(axis=1, keepdims=True) - M       # K x G x m x m
        b, ssr = solve(train)                          # K x G (x p)
        ki = np.argmin(ssr, axis=0)                    # best k per left-out country
        g = np.arange(self.G)
        bb, Mt = b[ki, g], M[ki, g]                    # G x p, G x m x m
        XX, Xy, yy = Mt[:, :-1, :-1], Mt[:, :-1, -1], Mt[:, -1, -1]
        sse = yy - 2 * np.einsum("gi,gi->g", bb, Xy) + np.einsum("gi,gij,gj->g", bb, XX, bb)
        return float(sse.sum())

    def inference(self, model, k=None):
        """Coefficients with country-clustered standard errors (country fixed effects), conditional on k."""
        d = self.d
        X = pd.DataFrame(basis(model, d.lS.to_numpy(float), k), index=d.index)
        X.columns = {"linear": ["slope"], "quadratic": ["linear", "square"], "broken": ["below", "above"],
                     "step": ["step"]}[model]
        b, V, G = ols(d.y, X, d.iso3, fe=d.iso3)
        return b, V, G


def ci(b, V, term=None, w=None):
    """Per cent effect with 95 % interval of a coefficient (term) or a combination (w: Series of weights)."""
    if w is None:
        est, se = float(b[term]), float(np.sqrt(V.loc[term, term]))
    else:
        est, se = float(w @ b[w.index]), float(np.sqrt(w @ V.loc[w.index, w.index] @ w))
    return pct(est), pct(est - Z * se), pct(est + Z * se)


def locality_means(d, minimum=LOCALITY_MINIMUM):
    g = d.groupby("locality_id")
    L = g.agg(y=("y", "mean"), n=("y", "size"), lS=("lS", "first"), S=("S", "first"), iso3=("iso3", "first"))
    return L[L.n >= minimum].reset_index()


def compare(d):
    """The four shapes on one data set: best k, intervals, AIC, cross-validation, coefficients."""
    sh = Shape(d)
    out = {"n": sh.n, "countries": sh.G, "localities": int(d.locality_id.nunique()),
           "grid": (float(sh.grid.min()), float(sh.grid.max()))}
    for model in MODELS:
        r = sh.best(model)
        r["cv_sse"] = sh.cross_validation(model)
        r["cv_r2"] = 100 * (1 - r["cv_sse"] / sh.null)
        b, V, G = sh.inference(model, r["k"] if model in ("broken", "step") else None)
        if model == "linear":
            r["slope"] = ci(b, V, "slope")
        elif model == "quadratic":
            r["square"] = ci(b, V, "square")
            for x0, nm in ((3.0, "slope_1k"), (6.0, "slope_1M")):
                r[nm] = ci(b, V, w=pd.Series({"linear": 1.0, "square": 2 * (x0 - CENTRE)}))
        elif model == "broken":
            r["below"], r["above"] = ci(b, V, "below"), ci(b, V, "above")
            r["difference"] = ci(b, V, w=pd.Series({"above": 1.0, "below": -1.0}))
        else:
            r["step"] = ci(b, V, "step")
        out[model] = r
    lin = out["linear"]
    for model in MODELS:
        out[model]["d_aic"] = out[model]["aic"] - lin["aic"]
        out[model]["cv_gain"] = 100 * (lin["cv_sse"] - out[model]["cv_sse"]) / lin["cv_sse"]
    out["best_cv"] = min(MODELS, key=lambda m: out[m]["cv_sse"])
    out["best_aic"] = min(MODELS, key=lambda m: out[m]["aic"])
    return out


def slope_above(d, cut):
    s = d[d.S >= cut]
    b, V, G = ols(s.y, pd.DataFrame({"slope": s.lS}, index=s.index), s.iso3, fe=s.iso3)
    return (*ci(b, V, "slope"), int(len(s)), int(G))


def village_drop(d):
    """Settlements below 5,000 against 1 to 5 million (classes as in the size-class figure): pooled and within
    countries, per pedestrian."""
    cls = pd.cut(d.S, CLASS_EDGES, right=False, labels=False)
    X = pd.get_dummies(cls).astype(float).drop(columns=[REFERENCE_CLASS])
    out = {"villages": int((cls == 0).sum()), "village_localities": int(d[cls == 0].locality_id.nunique())}
    if 0 not in X or out["village_localities"] < 5:
        return {**out, "pooled": None, "within": None}
    for key, fe in (("pooled", None), ("within", d.iso3)):
        b, V, G = ols(d.y, X, d.iso3, fe=fe)
        out[key] = ci(b, V, 0)
    return out


def reconcile(d, P, minimum=50):
    """Slope over all sizes per pedestrian and for locality means, pooled (as the main analysis's primary rows) and
    within countries, on all localities and on main-analysis-like localities (main sample, matched to an urban centre,
    >= minimum readings)."""
    main = d[(d["sample"] == "main") & d.locality_id.map(P.match).isin(MATCHED)]
    main = main[main.groupby("locality_id").y.transform("size") >= minimum]
    rows = {}
    for tag, s in (("all", d), ("main_like", main)):
        L = locality_means(s, minimum if tag == "main_like" else LOCALITY_MINIMUM)
        for fe in ("", "_within"):
            b, V, _ = ols(s.y, pd.DataFrame({"slope": s.lS}, index=s.index), s.iso3, fe=s.iso3 if fe else None)
            rows[f"pedestrians_{tag}{fe}"] = (*ci(b, V, "slope"), int(len(s)), int(s.locality_id.nunique()))
            b, V, _ = ols(L.y, pd.DataFrame({"slope": L.lS}, index=L.index), L.iso3, fe=L.iso3 if fe else None)
            rows[f"localities_{tag}{fe}"] = (*ci(b, V, "slope"), int(L.n.sum()), int(len(L)))
    return rows


def size_measure(d, P):
    """Settlement size from GHS-UCDB only (localities matched to an urban centre), and the listed population for
    every locality."""
    m = d.locality_id.map(P.match).isin(MATCHED)
    out = {"ucdb_only": village_drop(d[m]), "ucdb_rows": int(m.sum()),
           "ucdb_slope_above_50k": slope_above(d[m], 5e4)}
    alt = d.assign(S=d.locality_id.map(P.population_locality))
    alt = alt[alt.S > 0]
    alt["lS"] = np.log10(alt.S)
    out["listed"] = village_drop(alt)
    g = P[P.match.isin(MATCHED) & (P.population_locality > 0) & (P.ucdb_pop > 0)]
    out["listed_vs_ucdb_r"] = float(np.corrcoef(np.log10(g.population_locality), np.log10(g.ucdb_pop))[0, 1])
    out["listed_vs_ucdb_median_ratio"] = float((g.population_locality / g.ucdb_pop).median())
    out["listed_vs_ucdb_localities"] = int(len(g))
    return out


def influence(d):
    v = d[d.S < VILLAGE]
    top = v.locality_id.value_counts().index[:10]
    chan = v.channel.value_counts().index[:10]
    return {"base": village_drop(d), "without_10_largest_villages": village_drop(d[~d.locality_id.isin(top)]),
            "without_10_largest_village_channels": village_drop(d[~d.channel.isin(chan)]),
            "largest_villages_share": float(v.locality_id.isin(top).mean()),
            "largest_channels_share": float(v.channel.isin(chan).mean())}


def shape_results(tracks, data2, P):
    """tracks: step-frequency readings of the first stage (all valid walkers, combined sample); data2: the second
    stage's tables (crossing speed, step frequency v2), P: places."""
    sets = {"step_frequency": tracks.assign(lS=np.log10(tracks.S)).reset_index(drop=True)}
    cs = data2["crossing_speed"]
    sets["crossing_speed"] = cs.assign(lS=np.log10(cs.S)).reset_index(drop=True)
    foot = data2["step_frequency_footpath"]
    out = {}
    for name, d in sets.items():
        r = {"pedestrians": compare(d), "localities": compare(locality_means(d))}
        L = locality_means(d)
        r["above"] = {(w, cut): slope_above(x, cut) for w, x in (("pedestrians", d), ("localities", L))
                      for cut in (5e4, 2e5)}
        X = pd.DataFrame({"slope": d.lS}, index=d.index)
        b, V, G = mixed(d, X)
        r["mixed_linear"] = ci(b, V, "slope")
        k = r["pedestrians"]["broken"]["k"]
        X = pd.DataFrame({"below": np.minimum(d.lS, k), "above": np.maximum(d.lS - k, 0)}, index=d.index)
        b, V, G = mixed(d, X)
        r["mixed_broken"] = {"k": k, "below": ci(b, V, "below"), "above": ci(b, V, "above")}
        b, V, G = localities_equal(d, pd.DataFrame({"slope": d.lS}, index=d.index))
        r["localities_equal_pooled"] = ci(b, V, "slope")
        r["size_measure"] = size_measure(d, P)
        r["influence"] = influence(d)
        out[name] = r
    out["reconcile"] = {"step_frequency_box_files": reconcile(sets["step_frequency"], P),
                        "step_frequency_v2_footpath": reconcile(
                            foot.assign(lS=np.log10(foot.S)).reset_index(drop=True), P)}
    return out

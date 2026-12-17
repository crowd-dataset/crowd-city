"""Regressions of the city-size analysis: localities on population with intervals clustered by country, the mixed
model of single tracks, and contrasts within a video. Slopes of crossing speed are also converted to real units."""
import numpy as np
import pandas as pd
from scipy import optimize, stats

FT = 0.3048
CLASSIC_FTS = 0.86           # ft/s per tenfold population, Bornstein and Bornstein 1976
DETECTABLE = 2.80           # standard errors: smallest slope found with 80 % power at the 5 % level
CLASSIC = CLASSIC_FTS * FT   # m/s per tenfold population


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


class SlopeModel:
    """The regressions that also give real units.

    real: the measure is crossing speed, whose slopes are divided by a conversion constant (point value, interval and
    log-normal draws with mean mu and standard deviation sigma of the logarithm). All random draws come from one
    generator, so the order of the calls matters."""

    def __init__(self, real, constant, interval, mu, sigma, draws=200_000, seed=20261215):
        self.real, self.draws, self.seed, self.classic = real, draws, seed, CLASSIC
        self.rng = np.random.default_rng(seed)
        self.constant, (self.constant_lo, self.constant_hi) = constant, interval
        self.constant_draws = np.exp(self.rng.normal(mu, sigma, draws))

    def use_constant(self, constant, interval, mu, sigma):
        """Another conversion constant from here on, with the same standard normals behind its draws."""
        self.constant, (self.constant_lo, self.constant_hi) = constant, interval
        self.constant_draws = np.exp(np.random.default_rng(self.seed).normal(mu, sigma, self.draws))

    def real_units(self, b, se, mean):
        """Interval of a slope b with standard error se, in real units for speed, and its share of the classic
        relation."""
        out = {"slope": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "upper95_one_sided": b + 1.645 * se,
               "mde80": DETECTABLE * se, "pct_of_mean_per_tenfold": 100 * b / mean}
        if self.real:
            dr = self.rng.normal(b, se, self.draws) / self.constant_draws
            out.update({"real": b / self.constant, "real_lo": float(np.quantile(dr, .025)),
                        "real_hi": float(np.quantile(dr, .975)), "real_upper95": float(np.quantile(dr, .95)),
                        "real_pct_of_mean": 100 * b / self.constant / mean, "share_classic": b / self.constant /
                        self.classic, "share_classic_upper95": float(np.quantile(dr, .95)) / self.classic,
                        "real_mde80": DETECTABLE * se / self.constant, "real_mde80_ad_lo": DETECTABLE * se /
                        self.constant_lo, "real_mde80_share_classic": DETECTABLE * se / self.constant / self.classic})
        return out

    def row(self, name, L, x, covs=(), fe=False, note=""):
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
        r.update(self.real_units(b[1], se[1], d["mean"].mean()))
        return r

    def iv(self, d, x, z, B=2000):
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
        bs = np.array([est(d.iloc[np.concatenate([gi[c] for c in self.rng.choice(cs, len(cs))])]) for _ in range(B)])
        out = {"row": f"IV: {x} instrumented by {z}", "x": x, "n_localities": len(d), "n_countries": int(len(cs)),
               "slope": b, "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975)),
               "upper95_one_sided": float(np.quantile(bs, .95)), "first_stage_F_iid": float(F),
               "corr_x_z": float(np.corrcoef(d[x], d[z])[0, 1]), "pct_of_mean_per_tenfold": 100 * b / d["mean"].mean()}
        if self.real:
            dr = self.rng.choice(bs, self.draws) / self.constant_draws
            out.update({"real": b / self.constant, "real_lo": float(np.quantile(dr, .025)),
                        "real_hi": float(np.quantile(dr, .975)), "real_upper95": float(np.quantile(dr, .95)),
                        "share_classic": b / self.constant / self.classic,
                        "share_classic_upper95": float(np.quantile(dr, .95)) / self.classic})
        return out

    def control_row(self, name, b, se, n, nv, G, cl, mean, expected="negative"):
        z = b / se
        p1 = stats.norm.cdf(z) if expected == "negative" else stats.norm.sf(z)
        r = {"control": name, "cluster": cl, "b": b, "se": se, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "n": n,
             "videos": nv, "clusters": G, "p_one_sided": float(p1), "passes": bool(p1 < 0.05),
             "pct_of_mean": 100 * b / mean}
        if self.real:
            r["real"] = b / self.constant
            dr = self.rng.normal(b, se, self.draws) / self.constant_draws
            r["real_lo"], r["real_hi"] = (float(q) for q in np.quantile(dr, [.025, .975]))
        return r

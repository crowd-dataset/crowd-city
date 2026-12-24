"""How much the classic relation between city size and walking speed rests on single places.

The classic study timed pedestrians in 15 places (results/full_run/field/bornstein_1976.csv). Its slope, 0.86 ft/s per
tenfold population, is the yardstick of the main analysis (in % of our mean crossing speed per tenfold). Here the slope
is fitted again from the 15 places and tested: an OLS t interval and a bootstrap over places, the slope with each place
left out, the slope among larger and smaller places, and how many places, the most influential first, have to be
dropped before the interval includes a given value.
"""
import numpy as np
from scipy import stats

FT = 0.3048
MIN_PLACES = 4          # a subset is fitted only with at least this many places


def fit(lp, v):
    """OLS of v on lp: slope and its 95 % t interval."""
    lr = stats.linregress(lp, v)
    t = stats.t.ppf(0.975, len(lp) - 2)
    return lr.slope, lr.slope - t * lr.stderr, lr.slope + t * lr.stderr


def drops_until(lp, v, places, bound):
    """Drop places one at a time, at each step the one whose removal lowers the slope most (the most influential for a
    positive slope), until the lower 95 % limit is at or below bound. Returns the number dropped and their names in
    order; (None, names) if the lower limit stays above bound while at least 3 places remain."""
    keep = list(range(len(lp)))
    dropped = []
    while len(keep) >= 3:
        if fit(lp[keep], v[keep])[1] <= bound:
            return len(dropped), dropped
        if len(keep) == 3:
            break
        slopes = [fit(lp[[j for j in keep if j != i]], v[[j for j in keep if j != i]])[0] for i in keep]
        out = keep[int(np.argmin(slopes))]
        keep.remove(out)
        dropped.append(places[out])
    return None, dropped


def classic_check(places, population, speed_fts, pct_per_fts, cut=25_000, draws=10_000, seed=20261224):
    """places, population, speed in ft/s (arrays of the classic places); pct_per_fts: % of our mean crossing speed per
    ft/s, so that the slope is on the scale of the classic 19.7 % per tenfold. Every slope in the result is in that
    scale."""
    places = list(places)
    lp = np.log10(np.asarray(population, float))
    v = np.asarray(speed_fts, float)
    s = pct_per_fts
    b, lo, hi = fit(lp, v)
    res = {"n": len(lp), "slope": b * s, "lo": lo * s, "hi": hi * s, "slope_fts": b}
    rng = np.random.default_rng(seed)
    boot = []
    while len(boot) < draws:
        i = rng.integers(0, len(lp), len(lp))
        if np.ptp(lp[i]) > 0:
            boot.append(stats.linregress(lp[i], v[i]).slope * s)
    res["boot_lo"], res["boot_hi"] = (float(q) for q in np.percentile(boot, [2.5, 97.5]))
    res["boot_draws"], res["boot_seed"] = draws, seed
    loo = {}
    for k, p in enumerate(places):
        m = np.arange(len(lp)) != k
        loo[p] = fit(lp[m], v[m])[0] * s
    res["leave_one_out"] = loo
    res["loo_min_place"] = min(loo, key=loo.get)
    res["loo_max_place"] = max(loo, key=loo.get)
    pop = 10 ** lp
    res["cut"] = cut
    for key, m in (("large", pop >= cut), ("small", pop < cut)):
        res[f"{key}_n"] = int(m.sum())
        if m.sum() >= MIN_PLACES:
            bb, ll, hh = fit(lp[m], v[m])
            res[key] = (bb * s, ll * s, hh * s)
        else:
            res[key] = None
    for bound in (10.0, 0.0):
        res[f"drops_{bound:g}"] = drops_until(lp, v, places, bound / s)
    return res

"""Two exploratory checks of the settlement-size results (defined after both protocols' results).

A. One gridded population measure for every locality: WorldPop 2020 (unconstrained global mosaic, 1 km; WorldPop,
   www.worldpop.org, University of Southampton and partners, https://dx.doi.org/10.5258/SOTON/WP00647, CC BY 4.0),
   people within 2, 5 and 10 km of the locality's point (localities/worldpop_radius.csv.gz, made by
   tools/full_run/population_income/worldpop_radius.py). Primary radius 5 km, fixed before any outcome was computed: it
   covers a small town whole and the core of a city, it is the scale at which the 1976 places (towns judged by their
   municipal population) were described, and it is not as coarse as 2 km on a 1 km grid nor as regional as 10 km. The
   shape comparison (utils/city_size/settlement_shape.py) and the comparison below 5,000 are repeated with this
   measure as settlement size S, per pedestrian and with localities weighted equally.
B. Motor traffic as a covariate: vehicles (cars, motorcycles, buses, trucks; tracked boxes, the filming car left out)
   per minute of footage in each segment, from the box files (small_settlements/traffic.csv.gz, made by
   tools/full_run/small_settlements/traffic.py). log(1 + vehicles per minute) is added to the comparison below 5,000
   and to the broken-stick shape, and its own gradient with settlement size is shown.
"""
import numpy as np
import pandas as pd

from utils.city_size.settlement_shape import (CLASS_EDGES, REFERENCE_CLASS, ci, compare, locality_means, slope_above,
                                              village_drop)
from utils.city_size.small_settlements import ols

RADII = (2, 5, 10)
PRIMARY_RADIUS = 5
MIN_REFERENCE_LOCALITIES = 20     # the comparison below 5,000 needs this many localities of 1 to 5 million


def with_size(d, w, radius):
    """d with S = WorldPop population within radius (km) of the locality's point."""
    s = d.locality_id.map(w[f"worldpop_{radius}km"])
    d = d.assign(S=s)
    d = d[d.S > 0].copy()
    d["lS"] = np.log10(d.S)
    return d.reset_index(drop=True)


def measure_checks(w, P):
    """WorldPop against GHS-UCDB (matched localities) and against the listed population (log10, Pearson r)."""
    out = {}
    x = P.join(w, how="inner")
    for r in RADII:
        c = f"worldpop_{r}km"
        u = x[(x.match.isin(("contains", "nearest_within_10km"))) & (x.ucdb_pop > 0) & (x[c] > 0)]
        out[f"ucdb_{r}"] = (float(np.corrcoef(np.log10(u[c]), np.log10(u.ucdb_pop))[0, 1]), int(len(u)),
                            float((u[c] / u.ucdb_pop).median()))
        lst = x[(x.population_locality > 0) & (x[c] > 0)]
        out[f"listed_{r}"] = (float(np.corrcoef(np.log10(lst[c]), np.log10(lst.population_locality))[0, 1]),
                              int(len(lst)), float((lst[c] / lst.population_locality).median()))
    return out


def class_counts(d):
    cls = pd.cut(d.S, CLASS_EDGES, right=False, labels=False)
    return {int(k): (int((cls == k).sum()), int(d[cls == k].locality_id.nunique()))
            for k in range(len(CLASS_EDGES) - 1)}


def worldpop_results(sets, w):
    """sets: {measure: data with y, S, iso3, locality_id, ...}; S replaced by WorldPop at each radius."""
    out = {}
    for name, d in sets.items():
        r = {}
        for radius in RADII:
            x = with_size(d, w, radius)
            counts = class_counts(x)
            res = {"village": village_drop(x) if counts[REFERENCE_CLASS][1] >= MIN_REFERENCE_LOCALITIES else
                   {"villages": counts[0][0], "village_localities": counts[0][1], "pooled": None, "within": None},
                   "classes": counts,
                   "above": {(wt, cut): slope_above(z, cut) for wt, z in (("pedestrians", x),
                                                                          ("localities", locality_means(x)))
                             for cut in (5e4, 2e5)}}
            if radius == PRIMARY_RADIUS:
                res["pedestrians"] = compare(x)
                res["localities"] = compare(locality_means(x))
            else:
                res["pedestrians"] = {"linear": compare(x)["linear"]}
            r[radius] = res
        out[name] = r
    return out


# ------------------------------------------------------------------------------------------------- traffic
def add_traffic(d, traffic):
    v = d.segment.map(traffic.set_index("segment").vehicles_per_min)
    d = d.assign(log_vehicles=np.log1p(v))
    return d[d.log_vehicles.notna()].reset_index(drop=True)


def village_drop_cov(d, cov=None):
    """Below 5,000 against 1 to 5 million, pooled and within countries, optionally with covariates (columns of d)."""
    cls = pd.cut(d.S, CLASS_EDGES, right=False, labels=False)
    X = pd.get_dummies(cls).astype(float).drop(columns=[REFERENCE_CLASS])
    X.columns = [f"class{c}" for c in X.columns]
    if cov:
        X = pd.concat([X, d[cov]], axis=1)
    out = {}
    for key, fe in (("pooled", None), ("within", d.iso3)):
        b, V, G = ols(d.y, X, d.iso3, fe=fe)
        out[key] = ci(b, V, "class0")
        if cov:
            out[key + "_cov"] = ci(b, V, cov[0])
    return out


def broken_cov(d, k, cov=None):
    """Broken stick at breakpoint k (log10 S) with country fixed effects, optionally with covariates."""
    X = pd.DataFrame({"below": np.minimum(d.lS, k), "above": np.maximum(d.lS - k, 0)}, index=d.index)
    if cov:
        X = pd.concat([X, d[cov]], axis=1)
    b, V, G = ols(d.y, X, d.iso3, fe=d.iso3)
    return {"below": ci(b, V, "below"), "above": ci(b, V, "above")}


def loc_means_cov(d, minimum=10):
    g = d.groupby("locality_id")
    L = g.agg(y=("y", "mean"), n=("y", "size"), lS=("lS", "first"), S=("S", "first"), iso3=("iso3", "first"),
              log_vehicles=("log_vehicles", "mean"))
    return L[L.n >= minimum].reset_index()


def traffic_results(sets, traffic, shape):
    """sets: {measure: data}; shape: settlement_shape results (breakpoints per weighting)."""
    out = {}
    for name, d0 in sets.items():
        d = add_traffic(d0.assign(lS=np.log10(d0.S)), traffic)
        r = {"rows": int(len(d)), "rows_without_traffic": int(len(d0) - len(d))}
        for wt, x in (("pedestrians", d), ("localities", loc_means_cov(d))):
            k = shape[name][wt]["broken"]["k"]
            r[wt] = {"village": village_drop_cov(x), "village_cov": village_drop_cov(x, ["log_vehicles"]),
                     "broken": broken_cov(x, k), "broken_cov": broken_cov(x, k, ["log_vehicles"]), "k": k}
        out[name] = r
    # gradient of traffic itself: segment values, segments' locality sizes, both weightings
    seg = sets["step_frequency"].drop_duplicates("segment")[["segment", "locality_id", "iso3", "S"]]
    seg = seg.merge(traffic[["segment", "vehicles_per_min"]], on="segment")
    seg["y"] = np.log1p(seg.vehicles_per_min)
    seg["lS"] = np.log10(seg.S)
    L = seg.groupby("locality_id").agg(y=("y", "mean"), lS=("lS", "first"), S=("S", "first"), iso3=("iso3", "first"),
                                       n=("y", "size")).reset_index()
    g = {}
    for wt, x in (("segments", seg), ("localities", L)):
        for fe in ("pooled", "within"):
            b, V, G = ols(x.y, pd.DataFrame({"slope": x.lS}, index=x.index), x.iso3,
                          fe=x.iso3 if fe == "within" else None)
            g[(wt, fe)] = (*ci(b, V, "slope"), int(len(x)))
        g[(wt, "village")] = village_drop(x.assign(locality_id=x.locality_id))["within"]
    cls = pd.cut(seg.S, CLASS_EDGES, right=False, labels=False)
    g["class_median"] = {int(k): float(seg.vehicles_per_min[cls == k].median()) for k in sorted(cls.dropna().unique())}
    g["segments"], g["zero_share"] = int(len(seg)), float((seg.vehicles_per_min == 0).mean())
    out["gradient"] = g
    return out

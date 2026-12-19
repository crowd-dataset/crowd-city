"""Crossing speed from a speed model without inputs relative to the other pedestrians of the segment (sensitivity).

The production speed model uses five inputs relative to the segment's other pedestrians. This sensitivity scores the
same crossings (same gates, frame rate and drive limit) with the model whose only input is the track's own camera-
compensated speed proxy: the qualified candidate with the lowest cross-validated error among those without a
segment-relative input in the stored Waymo calibration (bounded variance calibration of a monotonic spline). The
choice, its fit and the decision rule were fixed before any of its city-size results (scripts in
tools/full_run/speed_model/). Its conversion to real units is recomputed for this
model (lidar average derivative x dashcam common response / lidar solo response), not reused.

Stored inputs: crossings/reliable_crossings_absolute_model.csv.gz (per crossing: the absolute model's estimate and the
production estimate recomputed from the same features, which must equal the stored speed) and
lidar/absolute_model_conversion.json (its lidar accuracy, responses and conversion constant)."""
from __future__ import annotations

import numpy as np

from utils.city_size.regression import CLASSIC, SlopeModel
from utils.city_size.values import count as i0
from utils.city_size.values import interval as ci
from utils.lidar.conversion import lognormal

SPECS = [("pooled_ghsl", "lpop_ghsl", (), False), ("pooled_map", "lpop_map", (), False),
         ("within_ghsl", "lpop_ghsl", (), True), ("within_map", "lpop_map", (), True),
         ("gdp_ghsl", "lpop_ghsl", ("lppp",), False), ("gdp_map", "lpop_map", ("lppp",), False)]
TABLE = "crossings/reliable_crossings_absolute_model.csv.gz"
CONVERSION = "lidar/absolute_model_conversion.json"


def absolute_model_results(src, data, main, checks):
    conv = src.json(CONVERSION)
    tracks = data.load("P_speed")
    alt = src.csv(TABLE, dtype={"track": str}).set_index(["segment", "track"])
    key = list(zip(tracks.segment, tracks.track.astype(str)))
    tracks["y_absolute"] = alt.speed_absolute.reindex(key).to_numpy()
    tracks["y_production"] = alt.speed_production.reindex(key).to_numpy()
    missing = int(tracks.y_absolute.isna().sum())
    checks("absolute model: analysed crossings without an estimate", missing, 0, 0, src.label(TABLE))
    checks("absolute model: production estimate recomputed from the same features = stored speed (max |diff|)",
           float((tracks.y_production - tracks.y).abs().max()), 0.0, 1e-5, src.label(TABLE))
    out = {"tracks": int(len(tracks)), "missing": missing, "lidar": conv["absolute"]["lidar"],
           "dashcam": conv["absolute"]["dashcam"], "constant": conv["absolute"]["common_shift"],
           "production_lidar": conv["production"]["lidar"], "production_constant": conv["production"]["common_shift"],
           "model": conv.get("model", {}),
           "r_tracks": float(np.corrcoef(tracks.y, tracks.y_absolute)[0, 1])}
    rows = {}
    for name, col, cst in (("absolute", "y_absolute", out["constant"]),
                           ("production", "y", out["production_constant"])):
        model = SlopeModel(True, cst["value"], cst["ci95"], *lognormal(*cst["ci95"]))
        T = tracks.assign(y=tracks[col])
        L50 = data.loc_table(T, 50)
        rr = {}
        for key_, x, covs, fe in SPECS:
            L = L50.dropna(subset=["lppp"]) if covs else L50
            r = model.row(key_, L, x, covs=covs, fe=fe)
            r["share"], r["share_lo"], r["share_hi"] = (100 * r[k] / CLASSIC for k in ("real", "real_lo", "real_hi"))
            rr[key_] = r
        rows[name] = rr
        if name == "absolute":
            out["r_locality_means"] = float(np.corrcoef(L50["mean"], data.loc_table(tracks, 50)["mean"])[0, 1])
    out["rows"] = rows["absolute"]
    out["rows_production_same_method"] = rows["production"]
    # the production rows computed here agree with the main table (pooled, urban centre: same mean, same constant)
    mp = main["P_speed"]["rows"]["pooled_ghsl"]
    checks("absolute-model rows: production, pooled urban centre, slope = main table", rows["production"]
           ["pooled_ghsl"]["slope"], mp["slope"], 1e-12, "main rows")
    checks("absolute-model rows: production, pooled urban centre, share = main table (%)", rows["production"]
           ["pooled_ghsl"]["share"], 100 * mp["share"], 1e-6, "main rows")
    # the table shows the production rows with the main table's own values (one set of draws for one quantity)
    for key_, r in rows["production"].items():
        m = main["P_speed"]["rows"][key_]
        checks(f"absolute-model rows: production, {key_}, localities = main table", r["n_localities"],
               m["n_localities"], 0, "main rows")
        # the share here is the slope over the classic slope, in the main table the exponent over the classic exponent
        # (with each row's own mean): the two agree to well below the printed precision
        checks(f"absolute-model rows: production, {key_}, share = main table (%)", r["share"], 100 * m["share"], 0.01,
               "main rows")
        r["share"], r["share_lo"], r["share_hi"] = (100 * m[k] for k in ("share", "share_lo", "share_hi"))
    sh = [r["share_hi"] for r in out["rows"].values()]
    out["max_upper"] = float(max(sh))
    out["all_exclude_classic"] = bool(max(sh) < 100)
    out["primary_upper_below_half"] = bool(out["rows"]["pooled_ghsl"]["share_hi"] < 50)
    return out


LABELS = {"pooled_ghsl": "Pooled, urban centre", "pooled_map": "Pooled, listed population",
          "within_ghsl": "Within country, urban centre", "within_map": "Within country, listed population",
          "gdp_ghsl": "With GDP per head, urban centre", "gdp_map": "With GDP per head, listed population"}
NAMES = {"pooled_ghsl": "PoolGhsl", "pooled_map": "PoolMap", "within_ghsl": "WithinGhsl", "within_map": "WithinMap",
         "gdp_ghsl": "GdpGhsl", "gdp_map": "GdpMap"}


def add_absolute_model_values(values, A):
    """Values and table of the sensitivity with the speed model without segment-relative inputs."""
    values.topic = "Speed model without segment-relative inputs (sensitivity)"
    add, add_ci = values.recorder("calculated in utils/city_size/absolute_model.py")
    lid, plid, k, pk = A["lidar"], A["production_lidar"], A["constant"], A["production_constant"]
    add("absN", A["tracks"], 0, "crossings", "absolute model: analysed crossings scored")
    add("absLidarR", lid["r_estimate_lidar"], 2, "", "absolute model: correlation of the out-of-sample estimate with "
        "lidar speed (lidar tracks of Waymo and Argoverse 2)")
    add("absLidarRProd", plid["r_estimate_lidar"], 2, "", "production model: the same correlation")
    add_ci("absAD", lid["AD"], *lid["AD_ci95"], 2, "", "absolute model: average derivative on lidar speed", sign=False)
    add("absESolo", lid["E_solo"], 2, "", "absolute model: response to a change of one track (lidar)")
    add("absECommonDash", A["dashcam"]["E_common"], 2, "", "absolute model: response to a change shared by the "
        "segment (dashcam sample)")
    add_ci("absK", k["value"], *k["ci95"], 3, "", "absolute model: common-shift constant", sign=False)
    add("absKProd", pk["value"], 3, "", "production model: common-shift constant (recomputed, = main)")
    add("absRTracks", A["r_tracks"], 2, "", "correlation of the two models' estimates over the analysed crossings")
    add("absRLoc", A["r_locality_means"], 2, "", "correlation of the two models' locality means (>= 50 tracks)")
    for key, r in A["rows"].items():
        n, lab = NAMES[key], LABELS[key][0].lower() + LABELS[key][1:]
        add_ci(f"abs{n}Share", r["share"], r["share_lo"], r["share_hi"], 1, "% of classic",
               f"absolute model, {lab}: slope as share of the classic relation")
        add(f"abs{n}N", r["n_localities"], 0, "localities", f"absolute model, {lab}: localities")
    add("absMaxUp", A["max_upper"], 1, "% of classic", "absolute model: largest upper 95 % limit of the six rows")
    add("absAllExclude", int(A["all_exclude_classic"]), 0, "", "absolute model, decision rule of the protocol: every "
        "row's 95 % CI excludes the classic relation (1 yes, 0 no)", text="yes" if A["all_exclude_classic"] else "no")
    L = [r"\begin{tabular}{lrrr}", r"\toprule",
         r"Row & $n$ & Production model & Without segment-relative inputs \\", r"\midrule"]
    for key, lab in LABELS.items():
        a, p = A["rows"][key], A["rows_production_same_method"][key]
        L.append(f"{lab} & {i0(a['n_localities'])} & {ci(p['share'], p['share_lo'], p['share_hi'], 1)} & "
                 f"{ci(a['share'], a['share_lo'], a['share_hi'], 1)} \\\\")
    L += [r"\midrule",
          f"Correlation with lidar speed (out of sample) & {i0(lid['n'])} & {plid['r_estimate_lidar']:.2f} & "
          f"{lid['r_estimate_lidar']:.2f} \\\\",
          f"Common-shift constant & & {pk['value']:.3f} & {k['value']:.3f} \\\\", r"\bottomrule", r"\end{tabular}"]
    values.table("absolute_model", L, "Crossing speed from a speed model without inputs relative to the segment's "
                 "other pedestrians (sensitivity, chosen and fixed before its results: the qualified candidate of the "
                 "Waymo calibration with the lowest cross-validated error among those without such inputs). Slope of "
                 "the locality mean on log10 population as % of the classic relation, 95 % CI clustered by country, "
                 "real units with each model's own common-shift constant (its uncertainty carried); the same "
                 "crossings, gates and localities as the main rows. Decision rule: consistent with the main result "
                 "if every row's CI excludes the classic relation.")

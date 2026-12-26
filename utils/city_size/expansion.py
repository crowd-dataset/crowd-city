"""Walking pace with more localities and footage (docs/protocol_expansion.md), from the stored tables in
results/full_run/expansion/ (written by tools/full_run/small_settlements/expand_build.py) and the tables of the earlier
analyses.

Places. The added footage carries the localities of the CROWD mapping of 24 December 2026. Every row of the earlier
analyses is placed in the current locality that holds the most of its segment's footage (overlap in time on the same
video, earlier_segments.csv.gz); a row whose footage lies in no current locality keeps its earlier place (its id plus
OLD_PLACE). Settlement size S follows the main analysis's rule (urban-centre population when matched, else the listed
population).

No pedestrian or second is counted twice: an added segment that overlaps footage processed earlier (possible in tier 3
up to 10 % of its length) is left out whole; an added row whose segment is already in the earlier table of the same
measure is left out (none expected: tier 2 adds crossing speed and exact-rate step frequency only for segments that had
neither); tier 2 adds no box-file step frequency (it was part of the first stage).

Samples: (a) enlarged = earlier rows (placed as above) plus added rows; (b) added = added rows alone. A locality is of
the main sample if it holds an earlier main-analysis row. Outcomes:
  E1  difference of each size class from 1 to 5 million, per cent with 95 % intervals: crossing speed (production
      model, also divided by K; absolute model) and step frequency (footpath walkers and crossers, exact rate; all
      walkers from box files); for the video-window measures main-sample localities below 50,000 are not used, as in
      the second stage and the size-class figure
  E2  slope per tenfold S over all sizes and below 50,000
  E3  the four shapes (linear, quadratic, broken stick, step) per pedestrian and on locality means
Models: least squares with country clusters (primary), within countries, mixed model, within channels (E1), and
localities weighted equally; locality-level versions use only localities with at least LOCALITY_MINIMUM valid rows.
For (a), the designs reported for the earlier analyses (both stages, the size-class figure, the shape analysis, the
exploratory contrasts, and the WorldPop and motor-traffic checks) are also repeated unchanged on the enlarged rows; the
WorldPop and traffic checks are also made on (b).

Primary choices and the versions reported beside them (protocol, clarifications of 25 December 2026): added footage of
a main-sample locality is main-sample footage (beside it: all added footage new); earlier rows take the current
locality of their footage (beside it: all earlier rows in their old localities).

Blind testing: blind=SEED (or the environment variable CROWD_EXPANSION_BLIND) shuffles the values of the added rows
across all added pedestrians of each measure before anything is calculated.
"""
import os

import numpy as np
import pandas as pd

from utils.city_size.measures import DRIVE_LIMIT_HOURS
from utils.city_size.settlement_shape import compare, locality_means
from utils.city_size.small_settlements import (FOLDER as SMALL, Z, exploratory, figure_data, fix_classes,
                                               label, mixed, ols, pct, places, stage1_decision, stage1_estimates,
                                               stage2_estimates)

FOLDER = "expansion"
OLD_PLACE = 10_000_000
LOCALITY_MINIMUM = 50
EDGES = [0, 5e3, 2e4, 5e4, 2e5, 1e6, 5e6, np.inf]
REFERENCE = label(1e6, 5e6)
KNOT = 5e4
VIDEO_MEASURES = ("crossing_speed", "crossing_speed_absolute_model", "step_frequency_footpath",
                  "step_frequency_crossers")
BOX_MEASURE = "step_frequency_all_walkers"
E1_MODELS = ("primary", "within_countries", "mixed", "within_channel", "localities_equal")
E2_MODELS = ("primary", "within_countries", "mixed", "localities_equal")
SHAPE_MEASURES = ("crossing_speed", "step_frequency_footpath", BOX_MEASURE)
ROW_COLUMNS = ["segment", "video", "locality_id", "iso3", "channel", "S", "value", "y", "sample"]


def available(src):
    return src.exists(f"{FOLDER}/segments.csv.gz")


# ----------------------------------------------------------------------------------------------- places
def unified_places(src, P_old):
    """Current localities (their ids) and earlier places (OLD_PLACE + id), with S, iso3, continent, urban-centre match
    and populations."""
    cur = src.csv(f"{FOLDER}/localities.csv.gz").set_index("id")
    old = P_old.copy()
    old.index = old.index + OLD_PLACE
    cols = ["iso3", "continent", "population_locality", "match", "ucdb_pop", "S"]
    return pd.concat([cur[cols], old[cols]])


def placement(src):
    """earlier segment -> current locality (NaN when its footage lies in no current locality)."""
    e = src.csv(f"{FOLDER}/earlier_segments.csv.gz", dtype={"segment": str})
    return e.set_index("segment").locality_id


def place_rows(d, where, P, reassign=True):
    """Rows of an earlier table in their places: current locality of their segment, else the earlier place."""
    d = d.copy()
    d["old_locality_id"] = d.locality_id
    if reassign:
        now = d.segment.map(where)
        d["locality_id"] = np.where(now.notna(), now, d.locality_id + OLD_PLACE).astype(np.int64)
    else:
        d["locality_id"] = (d.locality_id + OLD_PLACE).astype(np.int64)
    d["S"] = d.locality_id.map(P.S)
    d["iso3"] = d.locality_id.map(P.iso3)
    return d[d.S.notna()].copy()


# ----------------------------------------------------------------------------------------------- data
def earlier_data(small, where, P, reassign=True):
    """The earlier rows of every measure (as the earlier analyses used them), placed."""
    s1, s2 = small["stage1"], small["stage2"]
    data = {m: place_rows(s2["data"][m], where, P, reassign) for m in VIDEO_MEASURES}
    t = place_rows(s1["tracks"], where, P, reassign)
    t["lS"] = np.log10(t.S)
    data[BOX_MEASURE] = t
    seg = place_rows(s1["segments"], where, P, reassign)
    return data, seg


def added_data(src, P, main_places, blind=None, all_new=False):
    """Added rows of every measure, in the same columns as the earlier rows, and the left-out counts. all_new: every
    added row is labelled new (else main when its locality holds earlier main-sample rows)."""
    seg = src.csv(f"{FOLDER}/segments.csv.gz", dtype={"segment": str, "video": str, "channel": str})
    over = seg.overlap_s.fillna(0) > 0
    info = {"segments": int(len(seg)), "hours": float(seg.duration_s.sum() / 3600),
            "overlap_segments_left_out": int(over.sum()),
            "overlap_hours_left_out": float(seg[over].duration_s.sum() / 3600),
            "overlap_seconds_shared": float(seg[over].overlap_s.sum()),
            "segments_without_detections": int((~seg.has_detections.astype(bool)).sum())}
    seg = seg[~over].set_index("segment")
    long_drive = seg.drive_hours > DRIVE_LIMIT_HOURS

    def base(d, key):
        d = d[d[key].isin(seg.index)].copy()
        d["segment"] = d[key]
        s = seg.loc[d.segment]
        d["locality_id"] = s.locality_id.to_numpy()
        d["video"] = s.video.to_numpy()
        d["channel"] = s.channel.fillna(s.video).to_numpy()
        d["tier"] = s.tier.to_numpy()
        d["long_drive"] = long_drive.loc[d.segment].to_numpy()
        d["S"] = d.locality_id.map(P.S)
        d["iso3"] = d.locality_id.map(P.iso3)
        d["sample"] = np.where(d.locality_id.isin(main_places) & (not all_new), "main", "new")
        return d

    rng = np.random.default_rng(blind) if blind is not None else None

    def finish(d, value, drive_rule=True):
        """Valid rows; the 4.5 h drive rule applies to the video-window measures only, as in the earlier stages."""
        d = d.assign(value=value)
        d = d[~(d.long_drive & drive_rule) & d.S.notna() & (d.value > 0)].copy()
        if rng is not None:
            d["value"] = rng.permutation(d.value.to_numpy())
        d["y"] = np.log(d.value)
        return d

    out = {}
    c = base(src.csv(f"{FOLDER}/crossings.csv.gz", dtype={"segment": str, "track": str}), "segment")
    out["crossing_speed"] = finish(c, c.speed)[ROW_COLUMNS + ["tier"]]
    out["crossing_speed_absolute_model"] = finish(c, c.speed_absolute)[ROW_COLUMNS + ["tier"]]
    t = base(src.csv(f"{FOLDER}/tracks_v2.csv.gz", dtype={"stem": str, "track": str}), "stem")
    cr = t.crosser.astype(str).str.lower().isin(["true", "1"])
    out["step_frequency_footpath"] = finish(t[~cr], t[~cr].cad_hz)[ROW_COLUMNS + ["tier"]]
    out["step_frequency_crossers"] = finish(t[cr], t[cr].cad_hz)[ROW_COLUMNS + ["tier"]]
    if src.exists(f"{FOLDER}/valid_tracks.csv.gz"):
        bs = src.csv(f"{FOLDER}/box_segments.csv.gz", dtype={"segment": str, "channel": str})
        v = src.csv(f"{FOLDER}/valid_tracks.csv.gz", dtype={"segment": str})
        v = v.merge(bs.drop(columns=["locality_id"]), on="segment", how="inner")
        b = base(v, "segment")
        b["frame_rate"] = b.segment.str.rsplit("_", n=1).str[1].astype(float)
        b["valid"] = True
        b["crosser"] = b.crosser.astype(bool)
        b = finish(b, b.step_frequency_hz, drive_rule=False)
        b["step_frequency_hz"] = b.value
        b["lS"] = np.log10(b.S)
        out[BOX_MEASURE] = b.drop(columns=["long_drive"])
    info["long_drive_segments"] = int(long_drive.sum())
    return out, seg.reset_index(), info


def combine(early, added):
    """Enlarged rows; an added row whose segment is already in the earlier table of the measure is left out."""
    out, dropped = {}, {}
    for m, e in early.items():
        a = added.get(m)
        if a is None or a.empty:
            out[m], dropped[m] = e.reset_index(drop=True), 0
            continue
        dup = a.segment.isin(set(e.segment))
        dropped[m] = int(dup.sum())
        out[m] = pd.concat([e, a[~dup]], ignore_index=True)
    return out, dropped


# ----------------------------------------------------------------------------------------------- outcomes
def e1_rows(d, measure):
    """Rows of E1 and E2: for the video-window measures main-sample localities below 50,000 are not used."""
    if measure in VIDEO_MEASURES:
        d = d[~((d["sample"] == "main") & (d.S < KNOT))]
    return d


def locality_equal(d, X, minimum=LOCALITY_MINIMUM):
    """Localities with at least `minimum` rows, each weighted equally (least squares on locality means)."""
    d = d[d.groupby("locality_id").y.transform("size") >= minimum]
    if d.locality_id.nunique() < 3:
        raise ValueError(f"fewer than 3 localities with at least {minimum} rows")
    X = X.loc[d.index]
    L = pd.concat([d[["locality_id", "iso3", "y"]], X], axis=1).groupby("locality_id").agg(
        {"iso3": "first", "y": "mean", **{c: "first" for c in X.columns}})
    keep = L[X.columns].abs().sum() > 0
    return ols(L.y, L[X.columns[keep.to_numpy()]], L.iso3)


def fit(d, X, model):
    if model == "primary":
        return ols(d.y, X, d.iso3)
    if model == "within_countries":
        return ols(d.y, X, d.iso3, fe=d.iso3)
    if model == "within_channel":
        keep = d.channel.notna()
        return ols(d.y[keep], X[keep], d.iso3[keep], fe=d.channel[keep])
    if model == "mixed":
        return mixed(d, X)
    if model == "localities_equal":
        return locality_equal(d, X)
    raise ValueError(model)


def size_class(S):
    out = pd.Series(index=S.index, dtype=object)
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        out[(S >= lo) & (S < hi)] = label(lo, hi)
    return out


def e1_e2(data, k):
    rows = []
    for measure, d0 in data.items():
        d = e1_rows(d0, measure).reset_index(drop=True)
        cls = size_class(d.S)
        X1 = pd.get_dummies(cls).astype(float)
        X1 = X1.drop(columns=[REFERENCE]) if REFERENCE in X1 else X1.iloc[:, 0:0]   # no reference: no E1
        lS = np.log10(d.S)
        designs = [("E1", d, X1, E1_MODELS), ("E2_all", d, pd.DataFrame({"log10_S": lS}), E2_MODELS)]
        below = d[d.S < KNOT]
        designs.append(("E2_below_50k", below, pd.DataFrame({"log10_S": lS[below.index]}), E2_MODELS))
        for outcome, dd, X, models in designs:
            for model in models:
                try:
                    if len(dd) < 10 or dd.iso3.nunique() < 3 or X.shape[1] == 0:
                        raise ValueError("too few rows or countries")
                    b, V, G = fit(dd, X, model)
                except Exception as error:  # noqa: BLE001
                    rows.append({"measure": measure, "outcome": outcome, "model": model, "term": "",
                                 "note": str(error)})
                    continue
                for term in X.columns:
                    if term not in b.index:
                        continue
                    se = float(np.sqrt(V.loc[term, term]))
                    r = {"measure": measure, "outcome": outcome, "model": model, "term": term,
                         "pct": pct(b[term]), "pct_lo": pct(b[term] - Z * se), "pct_hi": pct(b[term] + Z * se),
                         "n": int(len(dd)), "clusters": int(G), "note": ""}
                    if measure == "crossing_speed":
                        for c in ("pct", "pct_lo", "pct_hi"):
                            r[c + "_div_K"] = r[c] / k
                    rows.append(r)
    return pd.DataFrame(rows)


def shapes(d, minimum_localities=20):
    """The four shapes, or a note when too few localities or countries remain."""
    if d.locality_id.nunique() < minimum_localities or d.iso3.nunique() < 3:
        return {"note": f"too few localities ({d.locality_id.nunique()}) or countries ({d.iso3.nunique()})"}
    return compare(d)


def e3(data):
    out = {}
    for measure in SHAPE_MEASURES:
        d = data[measure].assign(lS=lambda x: np.log10(x.S)).reset_index(drop=True)
        out[measure] = {"pedestrians": shapes(d), "localities": shapes(locality_means(d, LOCALITY_MINIMUM))}
    return out


def counts(data, hours_by_segment, P):
    """Localities, countries, hours and valid rows by size class, before and after the locality minimum."""
    rows = []
    for measure, d in data.items():
        cls = size_class(d.S)
        n = d.groupby("locality_id").y.transform("size")
        for c in [label(lo, hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])] + ["all"]:
            g = d if c == "all" else d[cls == c]
            kept = g[n.loc[g.index] >= LOCALITY_MINIMUM]
            segs = g.segment.unique()
            rows.append({"measure": measure, "class": c, "rows": int(len(g)),
                         "localities": int(g.locality_id.nunique()), "countries": int(g.iso3.nunique()),
                         "hours": float(hours_by_segment.reindex(segs).fillna(0).sum() / 3600),
                         "rows_filtered": int(len(kept)), "localities_filtered": int(kept.locality_id.nunique()),
                         "countries_filtered": int(kept.iso3.nunique())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- covariates
def covariate_tables(src, P_old):
    """WorldPop population around each place (current localities: expansion table; earlier places: stored table) and
    motor traffic per segment (stored table plus the added segments)."""
    w_old = src.csv("localities/worldpop_radius.csv.gz").set_index("id")
    w_old.index = w_old.index + OLD_PLACE
    w = pd.concat([src.csv(f"{FOLDER}/worldpop_radius.csv.gz").set_index("id"), w_old])
    tr = pd.concat([src.csv(f"{SMALL}/traffic.csv.gz"), src.csv(f"{FOLDER}/traffic.csv.gz")], ignore_index=True)
    tr = tr[tr.status == "ok"].drop_duplicates("segment", keep="first")
    return w, tr


def covariate_checks(data, shape_by_measure, w, tr, P):
    """The WorldPop and traffic checks of the earlier analyses on the given rows. shape_by_measure: breakpoints as in
    settlement_shape.shape_results ({step_frequency, crossing_speed: {pedestrians, localities: compare()}})."""
    from utils.city_size.worldpop_traffic import measure_checks, traffic_results, worldpop_results
    sets = {"step_frequency": data[BOX_MEASURE].reset_index(drop=True),
            "crossing_speed": data["crossing_speed"].reset_index(drop=True)}
    out = {}
    try:
        out["worldpop"] = {"checks": measure_checks(w, P.loc[P.index.isin(
            set(sets["step_frequency"].locality_id) | set(sets["crossing_speed"].locality_id))]),
            "results": worldpop_results(sets, w)}
    except Exception as error:  # noqa: BLE001
        out["worldpop"] = {"note": f"{type(error).__name__}: {error}"}
    try:
        out["traffic"] = traffic_results(sets, tr, shape_by_measure)
    except Exception as error:  # noqa: BLE001
        out["traffic"] = {"note": f"{type(error).__name__}: {error}"}
    return out


# ----------------------------------------------------------------------------------------------- repeated designs
def repeated(src, small, data, P, k, notes, w=None, tr=None):
    """The designs of the earlier analyses, unchanged, on the given rows."""
    s1 = small["stage1"]
    cp = s1["classic_pct"]
    t = data[BOX_MEASURE].reset_index(drop=True)
    classes, unsplit, ref_label = fix_classes(t, notes)
    R1 = stage1_estimates(t, classes, ref_label, cp)
    verdict = stage1_decision(R1, t, ref_label, unsplit, cp)
    video = {m: data[m].reset_index(drop=True) for m in VIDEO_MEASURES}
    R2, counts2, rule, pooled, within = stage2_estimates(video, k, notes)
    s1x = {"estimates": R1, "tracks": t, "class_edges": classes, "reference": ref_label, "classic_pct": cp}
    fig = figure_data(src, s1x, {"data": video}, k)
    from utils.city_size.settlement_shape import shape_results
    shape = shape_results(t, video, P)
    ex = exploratory(t, P, cp)
    cov = covariate_checks(data, shape, w, tr, P) if w is not None else None
    return {"stage1": R1, "stage1_verdict": verdict, "stage1_classes": [label(*c) for c in classes],
            "stage2": R2, "stage2_counts": counts2, "stage2_rule": rule, "figure": fig, "shape": shape,
            "exploratory": ex, "covariates": cov}


# ----------------------------------------------------------------------------------------------- all
def outcomes(enlarged, added, k, hours, P, with_added=True):
    est, shape = {"enlarged": e1_e2(enlarged, k)}, {"enlarged": e3(enlarged)}
    cnt = {"enlarged": counts(enlarged, hours, P)}
    if with_added:
        a = {m: d for m, d in added.items() if len(d)}
        est["added"], shape["added"], cnt["added"] = e1_e2(a, k), e3(added), counts(added, hours, P)
    return est, shape, cnt


def expansion_results(src, small, checks, log=print, blind=None, reassign=True, zero_added=False, repeat=True,
                      variants=True):
    """Everything of the expansion. blind: seed for shuffling the added values (testing before the cut-off);
    reassign=False and zero_added=True give the earlier analyses' rows unchanged (reproduction test). Primary: earlier
    rows in their current localities, added rows of main-sample localities labelled main; variants reported beside
    it: all added rows labelled new (all_new), earlier rows in their old places (old_places)."""
    if blind is None and os.environ.get("CROWD_EXPANSION_BLIND"):
        blind = int(os.environ["CROWD_EXPANSION_BLIND"])
    if blind is not None:
        log(f"Expansion: BLIND test, the values of the added rows are shuffled (seed {blind}); no estimate of this "
            "run describes the added footage.")
    P_old = places(src)
    P_all = unified_places(src, P_old)
    where = placement(src)
    early_now, _ = earlier_data(small, where, P_all, True)
    main_places = set()
    for d in early_now.values():
        main_places |= set(d.loc[d["sample"] == "main", "locality_id"])
    early = early_now if reassign else earlier_data(small, where, P_all, False)[0]
    added, seg_added, info = added_data(src, P_all, main_places, blind)
    if zero_added:
        added = {m: d.iloc[0:0] for m, d in added.items()}
    enlarged, dup = combine(early, added)

    def used_places(data):
        ids = set().union(*[set(d.locality_id) for d in data.values()])
        return P_all[P_all.index.isin(ids)]

    # the places of this analysis: those holding rows (reproduction test: every earlier place, as before)
    P = P_all[P_all.index >= OLD_PLACE] if (zero_added and not reassign) else used_places(enlarged)
    k = float(small["stage2"]["K"])
    durations = src.csv(f"{SMALL}/traffic.csv.gz", usecols=["segment", "duration_s"]).set_index("segment").duration_s
    hours = pd.concat([durations, seg_added.set_index("segment").duration_s])
    hours = hours[~hours.index.duplicated()]

    moved = {}
    for m, d in early.items():
        then_S, then_iso = d.old_locality_id.map(P_old.S), d.old_locality_id.map(P_old.iso3)
        moved[m] = {"rows": int(len(d)), "kept_earlier_place": int((d.locality_id >= OLD_PLACE).sum()),
                    "S_changed": int((~np.isclose(d.S, then_S)).sum()),
                    "country_changed": int((d.iso3 != then_iso).sum())}
    est, shape, cnt = outcomes(enlarged, added, k, hours, P, not zero_added)
    var = {}
    if variants and not zero_added:
        a_new = added_data(src, P_all, main_places, blind, all_new=True)[0]
        e_new = combine(early_now, a_new)[0]
        var["all_new"] = dict(zip(("estimates", "shape", "counts"),
                                  outcomes(e_new, a_new, k, hours, used_places(e_new))))
        e_old = combine(earlier_data(small, where, P_all, False)[0], added)[0]
        var["old_places"] = dict(zip(("estimates", "shape", "counts"),
                                     outcomes(e_old, added, k, hours, used_places(e_old), with_added=False)))
    notes, cov_added, w, tr = [], None, None, None
    if src.exists(f"{FOLDER}/worldpop_radius.csv.gz") and src.exists(f"{FOLDER}/traffic.csv.gz"):
        w, tr = covariate_tables(src, P_old)
    rep = repeated(src, small, enlarged, P, k, notes, w, tr) if repeat else None
    if w is not None and not zero_added:
        # breakpoints of the broken stick for the traffic check: the enlarged sample's (the added footage alone has
        # too few localities with 50 rows for its own locality-level shape)
        sh = rep["shape"] if rep is not None else {
            "step_frequency": shape["enlarged"][BOX_MEASURE], "crossing_speed": shape["enlarged"]["crossing_speed"]}
        cov_added = covariate_checks(added, sh, w, tr, used_places(added))
    # added rows already in the earlier table are left out (their number is reported); none may remain
    twice = sum(int(d.iloc[len(early[m]):].segment.isin(set(early[m].segment)).sum()) for m, d in enlarged.items())
    checks("expansion: added rows counted twice in the enlarged sample", twice, 0, 0, "utils/city_size/expansion.py")
    return {"info": info, "duplicates": dup, "placement": moved, "estimates": est, "shape": shape, "counts": cnt,
            "variants": var, "repeated": rep, "covariates_added": cov_added, "notes": notes, "blind": blind, "K": k,
            "source": src.label(f"{FOLDER}/segments.csv.gz"), "data": {"enlarged": enlarged, "added": added}}

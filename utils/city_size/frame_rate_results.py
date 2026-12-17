"""Third part of the results: frame-rate audit of the speed measure, step frequency of crossers restricted to confirmed
road crossings, octave-rule count, companion rows with joined ids only, the conversion constant by class of city size,
and the speeds at the exact against the rounded frame rate.

Inputs of this part only:
- footage/frame_rates.csv.gz: the frame-rate fields of each segment's surface-label manifest
  (tools/full_run/crossings/frame_rates.py). video_fps = ffprobe r_frame_rate of the video, the rate at which the
  rows of the
  detection file advance; source_fps = detection_fps = the integer in the file name.
- step_frequency/octave_count.json: valid readings with octave == 1 (tools/full_run/step_frequency/octave_count.py).

Definitions:
- Rate deviation of a segment: d = r_stem / r_exact - 1, r_exact = manifest video_fps. Classes |d| <= 0.11 %
  (30/29.97 and the like), 0.11-1 %, > 1 %, no manifest.
- Bias of a real-unit slope from the rate: speed inputs scale by r_stem / r_exact for every pedestrian of a segment
  (a common shift), so the estimate moves by E_c ln(r_stem / r_exact) of itself (E_c = response of the mean estimate
  to a change shared by every pedestrian of the segment, on the dashcam tracks: conversion
  common_shift.dashcam.elasticity_common) and the real-unit difference by E_c / kappa
  times the rate's log difference (kappa = the common-shift constant). Slope of the locality mean of
  100 ln(r_stem / r_exact) on log10 population (the main rows' samples and SEs), times E_c / kappa.
- Main rows: the six SPECS of main_results.py (utils/city_size/regression.py); shares as
  main_results.py (speed: slope / kappa / (vbar ln 10) / classic exponent; step frequency: log10 exponent x
  elasticity).
  The helper is checked against the main results on the full samples (point values exact).
"""
import numpy as np
import pandas as pd

from utils.city_size.measures import DRIVE_LIMIT_HOURS, SPLIT_HALVES
from utils.city_size.regression import CLASSIC, ols_cluster, within_video
from utils.city_size.sources import save_json


def frame_rate_results(src, data, cal, R, R2, lidar, check):
    ND = cal["draws"]
    LN10 = np.log(10)
    KB = data.constants["between"][0]                                  # common-shift constant (never typed)
    KBD = data.draws("between", 20261230)
    AD = cal["average_derivative"]
    WS = data.constants["within"][0]  # within-segment constant (companion contrasts)
    WSD = data.draws("within", 20261230)
    # response of the mean estimate to a change shared by every pedestrian of a segment, on the dashcam tracks
    EC = cal["common_shift"]["dashcam"]["elasticity_common"]["value"]
    CLASSIC_BETA = R["classic_beta_at_mean"]
    CLASSIC_PCT = R["classic_pct_per_tenfold_at_mean"]
    EPS_L = R["literature"]["eps_lit"]
    EPS_W = R["lidar_elasticity"]["eps_reverse"]
    EPS_W_DRAWS = lidar["elasticity_draws"]
    RNG = np.random.default_rng(20261231)
    SPECS = [("pooled_ghsl", "lpop_ghsl", (), False), ("pooled_map", "lpop_map", (), False),
             ("within_ghsl", "lpop_ghsl", (), True), ("within_map", "lpop_map", (), True),
             ("gdp_ghsl", "lpop_ghsl", ("lppp",), False), ("gdp_map", "lpop_map", ("lppp",), False)]
    res = {"constants": {"kappa": KB, "E_c": EC, "E_c_over_kappa": EC / KB, "AD": AD, "within_segment": WS}}

    def exponent_direct(L, x, covs=(), fe=False, speed=False):
        """As main_results.py: OLS of log10 locality mean (speed: rescaled by the constant) on x; slope and clustered
        SE."""
        d = L.dropna(subset=["mean", x, *covs]).copy()
        vbar = d["mean"].mean()
        d["mean"] = np.log10(vbar + (d["mean"] - vbar) / KB) if speed else np.log10(d["mean"])
        Xm = d[[x, *covs]].to_numpy(float)
        if fe:
            Xm = np.column_stack([Xm, pd.get_dummies(d.iso3, drop_first=True, dtype=float).to_numpy()])
        b, se, _ = ols_cluster(d["mean"].to_numpy(), Xm, d.iso3)
        return float(b[1]), float(se[1])

    def main_rows(X, speed, thr=50):
        """The six main rows of main_results.py for track table X (column y). Returns {spec: row dict}."""
        model = data.model(real=speed)
        L50 = data.loc_table(X, thr)
        out = {}
        for key, x, covs, fe in SPECS:
            L = L50.dropna(subset=["lppp"]) if covs else L50
            r = model.row(key, L, x, covs=covs, fe=fe)
            r = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
            vbar = L.dropna(subset=["mean", x, *covs])["mean"].mean()
            r["mean"] = vbar
            r["pct"], r["pct_lo"], r["pct_hi"] = (100 * r[k] / vbar for k in ("slope", "lo", "hi"))
            if speed:
                r["real_pct"] = 100 * r["slope"] / KB / vbar
                r["share"] = r["slope"] / KB / (vbar * LN10) / CLASSIC_BETA
                bd = RNG.normal(r["slope"], r["se"], ND)
                rd, sh = 100 * bd / KBD / vbar, bd / KBD / (vbar * LN10) / CLASSIC_BETA
                r["real_pct_lo"], r["real_pct_hi"] = (float(np.quantile(rd, q)) for q in (.025, .975))
                r["share_lo"], r["share_hi"] = (float(np.quantile(sh, q)) for q in (.025, .975))
            else:
                bd, sd_ = exponent_direct(L, x, covs, fe)
                r["beta"], r["beta_se"] = bd, sd_
                bdraw = RNG.normal(bd, sd_, ND)
                for tag, eps, ed in (("lit", EPS_L, EPS_L), ("lidar", EPS_W, EPS_W_DRAWS)):
                    r[f"share_{tag}"] = bd * eps / CLASSIC_BETA
                    sh = bdraw * ed / CLASSIC_BETA
                    r[f"share_{tag}_lo"], r[f"share_{tag}_hi"] = (float(np.quantile(sh, q)) for q in (.025, .975))
            out[key] = r
        return out, L50

    def check_against_main(rows, M, tag):
        for key, r in rows.items():
            m = R[M]["rows"][key]
            check(f"{tag}: {M} {key} slope = main results", r["slope"], m["slope"], 1e-12, "main results")
            check(f"{tag}: {M} {key} localities = main results", r["n_localities"], m["n_localities"], 0,
                  "main results")
            if M == "P_speed":
                check(f"{tag}: {M} {key} share = main results", r["share"], m["share"], 1e-12,
                      "main results")
                check(f"{tag}: {M} {key} share CI upper (draws) ~ main results", r["share_hi"], m["share_hi"], 0.01,
                      "main results")
            else:
                for t in ("lit", "lidar"):
                    check(f"{tag}: {M} {key} share {t} = main results", r[f"share_{t}"], m[f"share_{t}"], 1e-12,
                          "main results")
                check(f"{tag}: {M} {key} share lit CI upper ~ main results", r["share_lit_hi"], m["share_lit_hi"],
                      0.01, "main results")

    def restricted_rows(L50, speed):
        """Pooled rows below the classic study's largest place and below 1 million (robustness.py): % of the
        measure's
        mean of locality means at >= 50, shares as analysis2.add_shares."""
        model = data.model(real=speed)
        S1 = L50.dropna(subset=["lpop_ghsl"])
        mean = float(L50["mean"].mean())
        out = {}
        for cut, tag in ((R2["classic_max_pop"], "below_classic"), (1e6, "below1m")):
            r = model.row(tag, S1[S1.ucdb_pop < cut], "lpop_ghsl")
            r = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
            bd = RNG.normal(r["slope"], r["se"], ND)
            if speed:
                r["pct"] = 100 * r["slope"] / KB / mean
                d = 100 * bd / KBD / mean
                r["pct_lo"], r["pct_hi"] = (float(np.quantile(d, q)) for q in (.025, .975))
                r["share"] = 100 * r["pct"] / CLASSIC_PCT
                r["share_lo"], r["share_hi"] = (100 * r[k] / CLASSIC_PCT for k in ("pct_lo", "pct_hi"))
            else:
                r["pct"], r["pct_lo"], r["pct_hi"] = (100 * r[k] / mean for k in ("slope", "lo", "hi"))
                for t, eps, ed in (("lit", EPS_L, EPS_L), ("lidar", EPS_W, EPS_W_DRAWS)):
                    r[f"share_{t}"] = 100 * (100 * r["slope"] / mean * eps) / CLASSIC_PCT
                    sh = 100 * (100 * bd / mean * ed) / CLASSIC_PCT
                    r[f"share_{t}_lo"], r[f"share_{t}_hi"] = (float(np.quantile(sh, q)) for q in (.025, .975))
            out[tag] = r
        return out

    def shares_of(d):
        return {k: float(v) for k, v in d.items()}

    # ============================================================================== frame rates
    MR = src.csv("footage/frame_rates.csv.gz").set_index("stem")
    res["manifests"] = {"stems": int(len(MR)), "stems_main_store": int((MR.store == "main").sum()),
                        "copies_disagree": int(MR.video_fps_values.astype(str).str.contains(r"\|").sum()),
                        "source_eq_stem": float((MR.source_fps == MR.stem_rate).mean()),
                        "detection_ne_stem": int((MR.detection_fps != MR.stem_rate).sum()),
                        "video_ne_stem_gt_1e-3": int(((MR.video_fps - MR.stem_rate).abs() > 1e-3).sum())}
    MR["d"] = MR.stem_rate / MR.video_fps - 1
    ct = pd.crosstab(MR.stem_rate, MR.video_fps.round(3))
    res["manifests"]["crosstab_top"] = {f"{a}|{b}": int(n) for (a, b), n in ct.stack().loc[lambda s: s > 0]
                                        .sort_values(ascending=False).head(25).items()}
    BINS = [-np.inf, 0.0011, 0.01, np.inf]
    LAB = ["le011", "011to1", "gt1"]

    def dev_class(stems):
        d = stems.map(MR.d).abs()
        return pd.cut(d, BINS, labels=LAB).astype(object).where(d.notna(), "none"), stems.map(MR.d)

    def class_table(T, unit_cols):
        """Shares of tracks, stems and localities per deviation class (a stem/locality counts in the worst class it
        has)."""
        o = {"tracks": {k: float((T.cls == k).mean()) for k in LAB + ["none"]},
             "tracks_n": {k: int((T.cls == k).sum()) for k in LAB + ["none"]}, "n_tracks": int(len(T))}
        order = {"le011": 0, "011to1": 1, "gt1": 2, "none": 3}
        for u in unit_cols:
            w = T.assign(o=T.cls.map(order)).groupby(u).o.max().map({v: k for k, v in order.items()})
            o[u] = {k: float((w == k).mean()) for k in LAB + ["none"]}
            o[u + "_n"] = {k: int((w == k).sum()) for k in LAB + ["none"]}
            o["n_" + u] = int(len(w))
        o["max_abs_dev"] = float(T.dev.abs().max())
        return o

    PALL = src.csv("crossings/reliable_crossings.csv.gz", dtype={"video": str, "track": str})
    _stem_fps = PALL.segment.str.rsplit("_", n=1).str[1].astype(int)
    # fps is the exact rate; the name's rate is fps_name of the picks file
    _pk = src.csv("crossings/picks.csv.gz", usecols=["segment", "track", "fps_name"], dtype={"track": str})
    _pn = PALL[["segment", "track"]].merge(_pk, on=["segment", "track"], how="left", validate="1:1").fps_name
    check("picks fps_name = integer of the stem", float(_pn.fillna(_stem_fps).eq(_stem_fps).mean()), 1.0, 0,
          src.label("crossings/picks.csv.gz"))
    _ex = PALL.segment.map(MR.video_fps)
    check("speed table fps = exact rate of the manifest", float(np.isclose(PALL.fps, _ex.fillna(_stem_fps), rtol=1e-5,
                                                                           atol=0).mean()), 1.0, 0,
          src.label("crossings/reliable_crossings.csv.gz"))
    X = data.load("P_speed")
    fr = {}
    for tag, T in (("reliable_all", PALL.rename(columns={"locality_id": "loc"})), ("reliable_limit", X)):
        T = T.copy()
        T["cls"], T["dev"] = dev_class(T.segment)
        fr[tag] = class_table(T, ["segment", "loc"])
        if tag == "reliable_limit":
            g = T.assign(big=T.cls == "gt1").groupby("iso3")
            bc = pd.DataFrame({"tracks": g.size(), "gt1": g.big.sum()})
            bc["share"] = bc.gt1 / bc.tracks
            bc = bc[bc.gt1 > 0].sort_values("gt1", ascending=False)
            bc.to_csv(src.output / "data" / "framerate_gt1_by_country_speed.csv")
            fr["gt1_by_country"] = {i: {"tracks": int(r.tracks), "gt1": int(r.gt1), "share": float(r.share)} for i,
                                    r in bc.iterrows()}
            fr["gt1_countries"] = int(len(bc))
            fr["gt1_top_country_share_of_gt1"] = float(bc.gt1.iloc[0] / bc.gt1.sum()) if len(bc) else 0.0
            X = X.assign(cls=T.cls.values, dev=T.dev.values)
    res["framerate_speed"] = fr
    stop = fr["reliable_limit"]["tracks"]["gt1"] > 0.01 or fr["reliable_all"]["tracks"]["gt1"] > 0.01
    res["framerate_stop_rule_triggered"] = bool(stop)

    # step frequency: rate used = manifest video_fps (first_pass.rate_of), else the stem's integer
    SV = src.csv("step_frequency/tracks_v2.csv.gz", dtype={"track": str})
    RS = src.csv("step_frequency/segment_stats_v1.csv.gz", usecols=["stem", "rate_source"]).drop_duplicates()
    assert RS.stem.is_unique
    SV["rate_source"] = SV.stem.map(RS.set_index("stem").rate_source)
    SV["cls"], SV["dev"] = dev_class(SV.stem)
    sfr = {"valid": int(len(SV)), "rate_source_stem_valid": int((SV.rate_source == "stem").sum()),
           "rate_source_stem_stems": int(SV[SV.rate_source == "stem"].stem.nunique()),
           "rate_source_stem_crossers": int(((SV.rate_source == "stem") & SV.crosser).sum()),
           "rate_source_missing": int(SV.rate_source.isna().sum()),
           "classes_all_stems": class_table(SV.rename(columns={"stem": "segment"}), ["segment", "loc"]),
           "classes_fallback_stems": class_table(SV[SV.rate_source == "stem"].rename(columns={"stem": "segment"}),
                                                 ["segment", "loc"])}
    res["framerate_sf"] = sfr

    # 1c: could the deviation mimic a city-size effect? locality mean of 100 ln(r_stem / r_exact) on log10 population
    model = data.model(real=False)
    XL = X.assign(y=100 * np.log1p(X.dev))
    LL = data.loc_table(XL, 50)
    bias = {}
    for key, x, covs, fe in SPECS[:4]:
        r = model.row(key, LL, x, fe=fe)
        vbar = R["P_speed"]["rows"][key]["mean"]
        b = {"slope_pct_rate": r["slope"], "lo": r["lo"], "hi": r["hi"], "n_localities": r["n_localities"]}
        b.update({k + "_real": EC / KB * b[k] for k in ("slope_pct_rate", "lo", "hi")})
        # share of the classic relation: real % per tenfold x vbar / (100 x classic slope)
        for k in ("slope_pct_rate", "lo", "hi"):
            b[k + "_share"] = b[k + "_real"] * vbar / (100 * CLASSIC)
        b["share_of_main_share"] = b["slope_pct_rate_share"] / R["P_speed"]["rows"][key]["share"]
        bias[key] = b
    res["framerate_bias"] = bias
    res["framerate_bias"]["locality_mean_log_ratio_pct"] = {"mean": float(LL["mean"].mean()),
                                                            "sd": float(LL["mean"].std()),
                                                            "min": float(LL["mean"].min()),
                                                            "max": float(LL["mean"].max())}

    # 1d: sensitivity of the six speed rows
    full, _ = main_rows(X, True)
    check_against_main(full, "P_speed", "helper")
    sens = {}
    for tag, keep in (("no_dev_gt05", ~(X.dev.abs() > 0.005)), ("no_missing", X.cls != "none")):
        Xs = X[keep.values]
        rows, _ = main_rows(Xs, True)
        sens[tag] = {"dropped_tracks": int((~keep).sum()), "dropped_share": float((~keep).mean()), "rows": rows}
    res["framerate_sens_speed"] = sens

    # 1e: step frequency without the readings whose rate was the stem's integer
    sfs = {}
    for M in ("sf_v2_crossers", "sf_v2_footpath"):
        Xm = data.load(M)
        Xm["rate_source"] = Xm.stem.map(RS.set_index("stem").rate_source)
        f, _ = main_rows(Xm, False)
        check_against_main(f, M, "helper")
        keep = Xm.rate_source != "stem"
        rows, _ = main_rows(Xm[keep], False)
        sfs[M] = {"dropped_tracks": int((~keep).sum()), "tracks": int(len(Xm)), "rows": rows}
    res["framerate_sens_sf"] = sfs

    # ============================================================================== confirmed road crossings
    XC = data.load("sf_v2_crossers")
    L50c = data.loc_table(XC, 50)
    inL = XC["loc"].isin(L50c.index)
    comp = {}
    for tag, T in (("all", XC), ("loc50", XC[inL])):
        comp[tag] = {"crossers": int(len(T)), "selected": int((T.selected == 1).sum()),
                     "detector_only": int(((T.selected == 0) & (T.rule_d == 1)).sum()),
                     "selected_and_detector": int(((T.selected == 1) & (T.rule_d == 1)).sum()),
                     "selected_only": int(((T.selected == 1) & (T.rule_d == 0)).sum())}
        comp[tag]["selected_share"] = comp[tag]["selected"] / comp[tag]["crossers"]
    comp["before_limit"] = {"crossers": int(SV.crosser.sum()), "selected": int((SV.selected == 1).sum()),
                            "detector_only": int(((SV.selected == 0) & (SV.rule_d == 1)).sum())}
    lm_sel = XC[inL & (XC.selected == 1)].groupby("loc").y.mean()
    lm_det = XC[inL & (XC.selected == 0)].groupby("loc").y.agg(["mean", "size"])
    j = pd.concat([lm_sel.rename("sel"), lm_det["mean"].rename("det")], axis=1).dropna()
    comp["loc50_parts_r"] = float(j.corr().iloc[0, 1])
    comp["loc50_parts_n"] = int(len(j))
    lm_sel_n = XC[inL & (XC.selected == 1)].groupby("loc").size()
    j50 = j[(lm_sel_n.reindex(j.index) >= 50) & (lm_det["size"].reindex(j.index) >= 50)]
    comp["parts_both50_r"], comp["parts_both50_n"] = float(j50.corr().iloc[0, 1]), int(len(j50))
    comp["loc50_mean_sel"] = float(lm_sel.mean())
    comp["loc50_mean_detonly"] = float(XC[inL & (XC.selected == 0)].y.mean())
    comp["loc50_mean_sel_tracks"] = float(XC[inL & (XC.selected == 1)].y.mean())
    res["sf_composition"] = comp

    full_c, _ = main_rows(XC, False)
    check_against_main(full_c, "sf_v2_crossers", "helper")
    XS = XC[XC.selected == 1].copy()
    sel_rows, L50s = main_rows(XS, False)
    rr_full = restricted_rows(L50c, False)
    for t in ("below_classic", "below1m"):
        m = R2["robustness"]["sf_v2_crossers"]["rows"][f"{t}_pooled"]
        check(f"helper: sf_v2_crossers {t} pooled slope = robustness results", rr_full[t]["slope"], m["slope"], 1e-12,
              "robustness results")
        check(f"helper: sf_v2_crossers {t} pooled share lit = robustness results", rr_full[t]["share_lit"],
              m["share_lit"], 1e-9, "robustness results")
    sel_restr = restricted_rows(L50s, False)
    res["sf_selected"] = {"rows": sel_rows, "restricted": sel_restr, "localities_50": int(len(L50s)),
                          "countries_50": int(L50s.iso3.nunique()), "tracks": int(len(XS)),
                          "tracks_in_50": int(L50s.n.sum()), "mean_of_means": float(L50s["mean"].mean()),
                          "as_run_restricted": rr_full}

    # agreement with crossing speed across localities: the procedure of
    # tools/full_run/step_frequency/agreement_with_speed.py (all valid crossers of
    # tracks_v2 with a
    # locality, no drive limit, >= 30 per locality) for the as-run and the confirmed-only population; split-half
    # reliabilities by video (200 splits, Spearman-Brown) on the joined localities
    PL = pd.read_csv(src.output / "data" / "localities_P_speed.csv").set_index("loc")["mean"]
    P_ = PALL[~(PALL.drive_hours > DRIVE_LIMIT_HOURS)].rename(columns={"locality_id": "loc"})
    PV = P_.groupby(["loc", "video"]).speed.agg(s="sum", n="size").reset_index()
    rng_a = np.random.default_rng(9)

    def split_half(V, locs):
        V = V[V["loc"].isin(locs) & (V.n > 0)]
        V = V[V.groupby("loc").video.transform("size") >= 2]
        rs = []
        for _ in range(SPLIT_HALVES):
            V = V.assign(half=rng_a.integers(0, 2, len(V)))
            h = V.groupby(["loc", "half"])[["s", "n"]].sum()
            h = (h.s / h.n).unstack().dropna()
            r_ = np.corrcoef(h[0], h[1])[0, 1]
            rs.append(2 * r_ / (1 + r_))
        return float(np.mean(rs))

    SC = SV[SV.crosser & SV["loc"].notna()].copy()
    SC["loc"] = SC["loc"].astype(int)
    SC["video"] = SC.stem.str.rsplit("_", n=2).str[0]
    agr = {}
    for tag, T in (("as_run", SC), ("selected", SC[SC.selected == 1])):
        g = T.groupby("loc").cad_hz.agg(["mean", "size"])
        lm = g[g["size"] >= 30]["mean"]
        jj = pd.concat([lm.rename("sf"), PL.rename("p")], axis=1, join="inner").dropna()
        r_ = float(jj.corr().iloc[0, 1])
        n = len(jj)
        z = np.arctanh(r_)
        lo, hi = np.tanh(z - 1.96 / np.sqrt(n - 3)), np.tanh(z + 1.96 / np.sqrt(n - 3))
        Vs = T.groupby(["loc", "video"]).cad_hz.agg(s="sum", n="size").reset_index()
        rel_sf, rel_p = split_half(Vs, jj.index), split_half(PV, jj.index)
        k = np.sqrt(rel_sf * rel_p)
        agr[tag] = {"n": n, "r": r_, "lo": float(lo), "hi": float(hi), "rel_sf": rel_sf, "rel_p": rel_p,
                    "r_corrected": r_ / k, "rc_lo": float(lo / k), "rc_hi": float(hi / k)}
    agr["stored_as_run"] = R["agreement"]["crossers"]
    res["sf_selected"]["agreement"] = agr

    # ============================================================================== octave rule
    oc = src.json("step_frequency/octave_count.json")
    res["octave"] = {**oc, "cad_130_tracks_v2": int((SV.cad_hz.round(2) == 1.30).sum()),
                     "cad_130_crossers": int(((SV.cad_hz.round(2) == 1.30) & SV.crosser).sum()),
                     "cad_130_footpath": int(((SV.cad_hz.round(2) == 1.30) & ~SV.crosser).sum()),
                     "valid_v2": int(len(SV)), "valid_crossers": int(SV.crosser.sum()),
                     "valid_footpath": int((~SV.crosser).sum())}
    check("octave: halved valid (count) = readings at 1.30 Hz (tracks_v2)", oc["halved_valid"],
          res["octave"]["cad_130_tracks_v2"], 0, "results/full_run/step_frequency/octave_count.json")
    check("octave: valid readings (count) = tracks_v2 rows", oc["valid"], len(SV), 0,
          "results/full_run/step_frequency/octave_count.json")

    # ============================================================================== companion with joined ids only
    K = src.csv("crossings/companions.csv.gz", dtype={"track": str, "segment": str})
    Xk = X.merge(K, on=["segment", "track"], how="left")
    Xk = Xk[Xk.frames > 0]
    mean = X.y.mean()
    model = data.model(real=True)
    model.use_constant(*data.constants["within"])
    cmp = {"rows_with_companion": int(len(Xk)), "raw_unfiltered": int((Xk.ids == "raw_unfiltered").sum()),
           "raw_unfiltered_share": float((Xk.ids == "raw_unfiltered").mean())}
    for tag, T in (("all", Xk), ("joined", Xk[Xk.ids == "joined"])):
        for key, TT in (("companion_video_fe", T),
                        ("companion_vs_alone", T[(T.comp_primary == 1) | (T.any_near_loose == 0)])):
            b, se, n, nv, G = within_video(TT, "comp_primary", "video")
            d = 100 * RNG.normal(b, se, ND) / WSD / mean
            cmp[f"{tag}_{key}"] = {"b": b, "se": se, "n": n, "real_pct": 100 * b / WS / mean,
                                   "real_pct_lo": float(np.quantile(d, .025)),
                                   "real_pct_hi": float(np.quantile(d, .975))}
        cmp[f"{tag}_share"] = float(T.comp_primary.mean())
    check("companion (all ids) = main results control", cmp["all_companion_video_fe"]["b"],
          R["P_speed"]["controls"]["companion_video_fe"]["b"], 1e-12, "main results")
    res["companion_ids"] = cmp

    # ------------------------------------------------------------------ conversion constant by class of city size
    # The dashcam response to a change shared by the pedestrians of a segment differs by class of
    # urban-centre population (calibration.json common_shift.dashcam.elasticity_common_by_class; classes of
    # tools/full_run/lidar/dashcam_response.py). Check: each locality's deviation from the mean of the localities
    # is converted with the constant of its class, kappa x E_class / E_all (E_all = EC; a locality without a GHSL
    # centre:
    # kappa), and the six speed rows are fitted as usual. Added at the end, so no earlier random draw changes.
    ECC = cal["common_shift"]["dashcam"]["elasticity_common_by_class"] if "dashcam" in cal["common_shift"] else {}
    if ECC:
        CL_EDGES = [0, 1e5, 3e5, 1e6, 3e6, 1e7, 1e12]
        CL_LABS = ["<0.1 M", "0.1-0.3 M", "0.3-1 M", "1-3 M", "3-10 M", ">10 M"]
        assert set(CL_LABS) == set(ECC), ECC
        model = data.model(real=True)
        Lu = data.loc_table(X, 50)
        cls = pd.cut(Lu.ucdb_pop, CL_EDGES, labels=CL_LABS, right=False).astype(object)
        fac = (EC / cls.map(ECC).astype(float)).fillna(1.0)
        vb = Lu["mean"].mean()
        Lk = Lu.copy()
        Lk["mean"] = vb + (Lu["mean"] - vb) * fac
        cc = {}
        for key, x, covs, fe in SPECS:
            su, sk = (L.dropna(subset=["lppp"]) if covs else L for L in (Lu, Lk))
            ru, rk = model.row(key, su, x, covs=covs, fe=fe), model.row(key, sk, x, covs=covs, fe=fe)
            vbar = su.dropna(subset=["mean", x, *covs])["mean"].mean()
            sh = RNG.normal(rk["slope"], rk["se"], ND) / KBD / (vbar * LN10) / CLASSIC_BETA
            cc[key] = {"n_localities": rk["n_localities"], "real_pct_uniform": 100 * ru["slope"] / KB / vbar,
                       "real_pct_class": 100 * rk["slope"] / KB / vbar, "share_uniform": ru["slope"] / KB /
                       (vbar * LN10) / CLASSIC_BETA, "share_class": rk["slope"] / KB / (vbar * LN10) / CLASSIC_BETA,
                       "share_class_lo": float(np.quantile(sh, .025)), "share_class_hi": float(np.quantile(sh, .975))}
            check(f"class constant: uniform {key} share = main results", cc[key]["share_uniform"],
                  R["P_speed"]["rows"][key]["share"], 1e-12, "main results")
        res["class_constant"] = {"rows": cc, "localities": int(len(Lu)),
                                 "localities_without_class": int(cls.isna().sum()), "factor_min": float(fac.min()),
                                 "factor_max": float(fac.max()),
                                 "max_abs_share_diff_pp": float(max(abs(100 * (v["share_class"] - v["share_uniform"]))
                                                                    for v in cc.values())),
                                 "max_share_class_hi_pct": float(max(100 * v["share_class_hi"] for v in cc.values()))}

    # ------------------------------------------------------------------ exact against name rates
    # The six main rows of crossing speed with speeds at the rate in the file name and at the exact rate. Every
    # share uses
    # the classic exponent at the mean of its own table, as main_results.py. Both intervals come from the same
    # draws. Added
    # at the
    # end with its own generator, so no earlier random draw changes.
    def speed_rows(X):
        model = data.model(real=True)
        L50 = data.loc_table(X, 50)
        cb = CLASSIC / (float(L50.dropna(subset=["lpop_ghsl"])["mean"].mean()) * LN10)
        rng, o = np.random.default_rng(20261232), {}
        for key, x, covs, fe in SPECS:
            L = L50.dropna(subset=["lppp"]) if covs else L50
            r = model.row(key, L, x, covs=covs, fe=fe)
            vbar = L.dropna(subset=["mean", x, *covs])["mean"].mean()
            sh = rng.normal(r["slope"], r["se"], ND) / KBD / (vbar * LN10) / cb
            o[key] = {k: r[k] for k in ("slope", "se", "lo", "hi", "n_localities", "n_countries")}
            o[key].update(mean=vbar, real_pct=100 * r["slope"] / KB / vbar, share=r["slope"] / KB / (vbar * LN10) / cb,
                          share_lo=float(np.quantile(sh, .025)), share_hi=float(np.quantile(sh, .975)))
        return o

    _T = {"name": "_name_rate", "exact": ""}
    sr = {s: speed_rows(data.load("P_speed", f"crossings/reliable_crossings{_T[s]}.csv.gz")) for s in _T}
    for key in sr["exact"]:
        check(f"speed {key} share at the main speeds = main results", sr["exact"][key]["share"],
              R["P_speed"]["rows"][key]["share"], 1e-12, "main results")
    _a, _b = (src.csv(f"crossings/picks{_T[s]}.csv.gz", usecols=["segment", "track", "valid", "speed_P"],
                      dtype={"track": str}) for s in ("name", "exact"))
    assert (_a.segment == _b.segment).all() and (_a.track == _b.track).all()
    va, vb = _a.valid == 1, _b.valid == 1
    _d = (_b.speed_P - _a.speed_P)[va & vb]
    _rates = src.csv("crossings/exact_rate_replay.csv.gz", usecols=["segment", "kind", "track"], dtype=str)
    res["framerate_exact"] = {"picks_recomputed": int((_rates.kind == "exact").sum()),
                              "segments_recomputed": int(_rates.segment.nunique()), "reliable_before": int(va.sum()),
                              "reliable_after": int(vb.sum()), "gained": int((vb & ~va).sum()),
                              "lost": int((va & ~vb).sum()), "mean_change": float(_d.mean()),
                              "changed_gt_005": int((_d.abs() > 0.05).sum()), "rows": sr,
                              "max_abs_share_diff_pp": float(max(abs(100 * (sr["exact"][k]["share"] -
                                                                            sr["name"][k]["share"]))
                                                                 for k in sr["name"]))}
    return save_json(res, src.output / "frame_rate_results.json")

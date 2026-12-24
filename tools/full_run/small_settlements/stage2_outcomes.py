"""Outcomes of the second stage of the small-settlement extension, as its protocol
(docs/protocol_small_settlements_stage2.md) specifies: crossing speed (production model; also divided by K; also the
absolute model) and the step frequency of footpath walkers (and, secondary, of crossers), new localities below 50,000
inhabitants against the main analysis's stored values for settlements of 1 to 5 million (reference) and, as a check,
of 200,000 or more.

Usage: python stage2_outcomes.py STAGE2_DIR MAPPING OUT_PREFIX
STAGE2_DIR holds picks_stage2.csv.gz, tracks_v2_stage2.csv.gz, stage2_all_segments.csv.gz and
segment_rule_counts.csv.gz (made by the stage-2 run); the main analysis's values are read from results/full_run/.
The environment variable ABSOLUTE_MODEL names the model file of the absolute speed model (its "components")."""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from tools.full_run.small_settlements.outcomes import Z, mixed, ols, pct, settlement_size  # noqa: E402
from utils.city_size.measures import DRIVE_LIMIT_HOURS, drives  # noqa: E402
import speed_estimation_harness as H  # noqa: E402

STORED = REPO / "results" / "full_run"
CLASSES = [(0, 5e3, "<5k"), (5e3, 2e4, "5k-20k"), (2e4, 5e4, "20k-50k")]
REFERENCES = {"1M-5M": (1e6, 5e6), ">=200k": (2e5, np.inf)}
MINIMUM = {"pedestrians": 200, "localities": 20, "countries": 5}
K = json.load(open(STORED / "lidar" / "conversion_constants.json"))
MODELS = ["primary", "mixed", "within_countries", "within_channel", "localities_equal"]


def k_value():
    """K = share of a real speed difference that the production speed model passes on (stored lidar check)."""
    item = K["constants"]["common"]
    return float(item["value"]), "constants.common"


def load(stage2, mapping_path):
    m = pd.read_csv(mapping_path, dtype=str, keep_default_na=False)
    places = settlement_size(mapping_path)
    vid_ch = {}
    for r in m.itertuples():
        vs = [x.strip() for x in r.videos.strip("[]").split(",") if x.strip()]
        cs = [x.strip() for x in r.channel.strip("[]").split(",") if x.strip()]
        for v, c in zip(vs, cs):
            vid_ch.setdefault(v, c)
    hours = {v: h for v, (_, h) in drives(m).items()}
    seg = pd.read_csv(stage2 / "stage2_all_segments.csv.gz").set_index("stem")

    def finish(d, sample):
        d = d.copy()
        d["S"] = d.locality_id.map(places.S)
        d["iso3"] = d.locality_id.map(places.iso3)
        d["channel"] = d.video.map(vid_ch).fillna(d.video)
        d["hours"] = d.video.map(hours)
        d = d[~(d.hours > DRIVE_LIMIT_HOURS) & d.S.notna() & (d.value > 0)]
        d["y"] = np.log(d.value)
        d["sample"] = sample
        return d[["segment", "video", "locality_id", "iso3", "channel", "S", "value", "y", "sample"]]

    out = {}
    # crossing speed, new localities: the run's road-rule picks with a valid speed (exact rate of the video)
    p = pd.read_csv(stage2 / "picks_stage2.csv.gz", dtype={"prediction_track_id": str})
    p = p[p.speed_status == "valid"].rename(columns={"source_id": "segment", "prediction_track_id": "track"})
    p["locality_id"] = p.segment.map(seg.locality_id)
    p["video"] = p.segment.str.rsplit("_", n=2).str[0]
    comp = json.load(open(os.environ["ABSOLUTE_MODEL"]))["components"]  # model file of the absolute speed model
    p["absolute"] = [H.component_prediction(types.SimpleNamespace(compensated_robust_speed_proxy_mps=v), comp)
                     if np.isfinite(v) else np.nan for v in p.compensated_robust_speed_proxy_mps]
    # crossing speed, main analysis: stored reliable crossings (exact rate) and their absolute-model speeds
    r = pd.read_csv(STORED / "crossings/reliable_crossings.csv.gz", dtype={"track": str, "video": str})
    a = pd.read_csv(STORED / "crossings/reliable_crossings_absolute_model.csv.gz", dtype={"track": str})
    r = r.merge(a[["segment", "track", "speed_absolute"]], on=["segment", "track"], how="left")
    out["crossing_speed"] = pd.concat([finish(p.assign(value=p.estimated_crossing_speed_mps), "new"),
                                       finish(r.assign(value=r.speed), "main")])
    out["crossing_speed_absolute_model"] = pd.concat([finish(p.assign(value=p.absolute), "new"),
                                                      finish(r.assign(value=r.speed_absolute), "main")])
    # step frequency (validity rule v2, exact rate), crosser = box rule or road rule, as in the main analysis
    tn = pd.read_csv(stage2 / "tracks_v2_stage2.csv.gz", dtype={"track": str})
    tm = pd.read_csv(STORED / "step_frequency/tracks_v2.csv.gz", dtype={"track": str})
    for name, crosser in (("step_frequency_footpath", False), ("step_frequency_crossers", True)):
        parts = []
        for t, sample in ((tn, "new"), (tm, "main")):
            t = t[(t.crosser.astype(bool) == crosser) & t["loc"].notna()].copy()
            t["locality_id"] = t["loc"].astype(int)
            t["segment"] = t.stem
            t["video"] = t.stem.str.rsplit("_", n=2).str[0]
            parts.append(finish(t.assign(value=t.cad_hz), sample))
        out[name] = pd.concat(parts)
    return out, seg, p


def classes_for(d, log):
    """Classes of the new localities; a class short of the minimum is merged with its neighbour nearer the
    reference."""
    cls = [list(c) for c in CLASSES]
    while True:
        short = None
        for i, (lo, hi, lab) in enumerate(cls):
            g = d[(d["sample"] == "new") & (d.S >= lo) & (d.S < hi)]
            if not (len(g) >= MINIMUM["pedestrians"] and g.locality_id.nunique() >= MINIMUM["localities"]
                    and g.iso3.nunique() >= MINIMUM["countries"]):
                short = i
                break
        if short is None or len(cls) == 1:
            return [tuple(c) for c in cls]
        lo, hi, lab = cls[short]
        if short + 1 < len(cls):
            nlo, nhi, nlab = cls[short + 1]
            cls[short:short + 2] = [[lo, nhi, f"{lab.split('-')[0]}-{nlab.split('-')[-1]}" if "-" in nlab
                                     else f"{lab}+{nlab}"]]
        else:
            log(f"class {lab} short of the minimum and has no neighbour nearer the reference: kept as it is")
            return [tuple(c) for c in cls]
        log(f"class {lab} short of the minimum: merged towards the reference")


def sample_rows(d, classes, ref):
    lo, hi = REFERENCES[ref]
    new = d[(d["sample"] == "new") & (d.S < 5e4)].copy()
    new["cls"] = None
    for clo, chi, lab in classes:
        new.loc[(new.S >= clo) & (new.S < chi), "cls"] = lab
    main = d[(d["sample"] == "main") & (d.S >= lo) & (d.S < hi)].copy()
    main["cls"] = "reference"
    return pd.concat([new, main], ignore_index=True)


def fit(d, X, model):
    if model == "primary":
        return ols(d.y, X, d.iso3)
    if model == "within_countries":
        return ols(d.y, X, d.iso3, fe=d.iso3)
    if model == "within_channel":
        return ols(d.y, X, d.iso3, fe=d.channel)
    if model == "mixed":
        return mixed(d, X)
    if model == "localities_equal":
        d = d[d.groupby("locality_id").y.transform("size") >= 10]
        L = pd.concat([d[["locality_id", "iso3", "y"]], X.loc[d.index]], axis=1).groupby("locality_id").agg(
            {"iso3": "first", "y": "mean", **{c: "first" for c in X.columns}})
        return ols(L.y, L[X.columns], L.iso3)
    raise ValueError(model)


def outcomes(d, classes, ref, log, tag):
    rows = []
    s = sample_rows(d, classes, ref)
    X1 = pd.get_dummies(s.cls).astype(float).drop(columns=["reference"])
    s2 = s.assign(lS=np.log10(s.S))
    X2 = pd.DataFrame({"log10_S": s2.lS}, index=s2.index)
    for model in MODELS:
        for outcome, dd, X in (("S1", s, X1), ("S2", s2, X2)):
            try:
                b, V, G = fit(dd, X, model)
            except Exception as error:  # noqa: BLE001
                log(f"{tag} | {ref} | {outcome} | {model}: not estimable ({error})")
                continue
            for term in X.columns:
                if term not in b.index:
                    continue
                se = float(np.sqrt(V.loc[term, term]))
                row = {"measure": tag, "reference": ref, "outcome": outcome, "model": model, "term": term,
                       "estimate_pct": pct(b[term]), "lo_pct": pct(b[term] - Z * se), "hi_pct": pct(b[term] + Z * se),
                       "n": int(len(dd)), "clusters": int(G)}
                rows.append(row)
                log(f"{tag} | ref {ref} | {outcome} | {model} | {term}: {row['estimate_pct']:+.2f} % "
                    f"[{row['lo_pct']:+.2f}, {row['hi_pct']:+.2f}] (n {row['n']}, clusters {G})")
    counts = s.groupby("cls").agg(n=("y", "size"), localities=("locality_id", "nunique"),
                                  countries=("iso3", "nunique"),
                                  mean=("value", "mean"))
    log(f"{tag} | ref {ref} | rows by class:\n{counts.round(4).to_string()}")
    return rows, counts


def main():
    stage2, mapping, prefix = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    lines = []

    def log(text):
        print(text, flush=True)
        lines.append(str(text))

    k, k_key = k_value()
    log(f"K = {k:.4f} (results/full_run/lidar/conversion_constants.json, '{k_key}'; 95 % interval 0.254 to 0.470 as "
        "in the protocol)")
    data, seg, picks = load(stage2, mapping)
    allrows, verdict = [], {}
    for tag, d in data.items():
        classes = classes_for(d, log)
        log(f"{tag}: classes {[c[2] for c in classes]}")
        for ref in REFERENCES:
            rows, counts = outcomes(d, classes, ref, log, tag)
            allrows += rows
    R = pd.DataFrame(allrows)
    # divided by K (production model only)
    cs = R.measure == "crossing_speed"
    for c in ("estimate_pct", "lo_pct", "hi_pct"):
        R.loc[cs, c.replace("_pct", "_pct_div_K")] = R.loc[cs, c] / k
    R.to_csv(f"{prefix}.csv", index=False, float_format="%.4f")

    def get(model):
        x = R[cs & (R.reference == "1M-5M") & (R.outcome == "S1") & (R.model == model)
              & (R.term.str.startswith("<5k"))]
        return x.iloc[0] if len(x) else None

    pooled, within = get("primary"), get("within_countries")
    a = pooled is not None and within is not None and pooled.hi_pct < 0 and within.hi_pct < 0
    b = pooled is not None and pooled.lo_pct_div_K > -2
    verdict = ("(a) confirms the village drop" if a else
               "(b) contradicts the village drop" if b else "(c) inconclusive")
    log(f"Decision (crossing speed, production model, class below 5,000 vs 1-5 million): {verdict}")
    for name, x in (("pooled", pooled), ("within countries", within)):
        if x is not None:
            log(f"  {name}: {x.estimate_pct:+.2f} % [{x.lo_pct:+.2f}, {x.hi_pct:+.2f}]; divided by K "
                f"{x.estimate_pct_div_K:+.2f} % [{x.lo_pct_div_K:+.2f}, {x.hi_pct_div_K:+.2f}]")
    # descriptive: road rule among box-rule crossers, reliable speeds, by class
    rc = pd.read_csv(stage2 / "segment_rule_counts.csv.gz").set_index("stem")
    places = settlement_size(mapping)
    rc["S"] = rc.index.map(seg.locality_id).map(places.S)
    picks_valid = picks.groupby("segment").size()
    rc["reliable"] = picks_valid.reindex(rc.index).fillna(0)
    desc = {}
    for lo, hi, lab in CLASSES:
        g = rc[(rc.S >= lo) & (rc.S < hi)]
        desc[lab] = {"box_rule_crossers": int(g.box_rule.sum()), "road_rule_picks": int(g.road_rule.sum()),
                     "box_rule_crossers_picked_by_road_rule_share": float(g.both.sum() / max(g.box_rule.sum(), 1)),
                     "picks_with_valid_speed_share": float(g.reliable.sum() / max(g.road_rule.sum(), 1))}
        log(f"descriptive {lab}: {desc[lab]}")
    json.dump({"verdict": verdict, "K": k, "pooled_lt5k": None if pooled is None else pooled.to_dict(),
               "within_lt5k": None if within is None else within.to_dict(), "descriptive": desc},
              open(f"{prefix}.json", "w"), indent=1, default=float)
    Path(f"{prefix}.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

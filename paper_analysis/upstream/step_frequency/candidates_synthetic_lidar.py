"""Candidate definitions of step frequency, criteria 1 (synthetic) and 2 (Waymo), for every candidate;
candidates_merge.py joins them with criteria 3 and 4 of candidates_footage.py.

Synthetic: the same 12 cells and the same random draws as the first definition v1 (cadence_box.py, rng seed 20261210,
nulls
drawn first), so the v1 row reproduces first_definition_check.json. Validity as in candidates_footage.py; the duration
rule is
applied to the cell's nominal duration (a cell shorter than the candidate's minimum is not applicable: the estimator
does not report such tracks). An applicable cell with fewer than 10 valid tracks fails.
Waymo: the 193 calibration tracks as in cadence_box.py; rho = Spearman of the reported cadence with lidar speed over
the candidate's valid tracks; pass rho >= 0.31 with at least 10 valid tracks."""
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402
import cadence_box as cb  # noqa: E402

Q1 = 9.809912655253058
QS = [Q1, 14.28, 20.58]
MS = [0.0, 0.05, 0.10, 0.15]
OCT = ["v1", "invalid"]
DOMS = [1.0, 1.25, 1.5, 2.0]
DURS = [3.0, 4.0, 5.0]
HS = [0.08, 0.10, 0.15]


def features(t, w, h, fps):  # as track_features.py features(), without the spectrum copy
    fmax = min(4.5, 0.45 * fps)
    freqs = np.arange(0.5, fmax, 0.01)
    P = (cb.spectrum(t, cb.detrend(t, np.log(w / h)), freqs) + cb.spectrum(t, cb.detrend(t, np.log(w)), freqs)) / 2
    med = float(np.median(P)) or 1e-12
    band = (freqs >= 1.3) & (freqs <= 2.7)
    loc = np.r_[False, (P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:]), False] & band
    idx = np.where(loc)[0]
    top = idx[np.argsort(P[idx])[::-1][:3]] if len(idx) else []
    out = {"p1": np.nan, "p2": np.nan, "octave": 0, "peak_raw": np.nan}
    if len(top):
        i = top[0]
        out["p1"] = float(P[i] / med)
        if len(top) > 1:
            out["p2"] = float(P[top[1]] / med)
        f = freqs[i]
        out["peak_raw"] = float(f)
        jh = int(np.argmin(np.abs(freqs - f / 2)))
        if f / 2 >= 1.3 and P[jh] >= 0.5 * P[i]:
            out["octave"] = 1
    return out


def row(t, w, h, rate, **kw):
    cad, q = cb.cadence(t, w, h, rate)
    return dict(cad=cad, q=q, med_h=float(np.median(h)), **features(t, w, h, rate), **kw)


def valid(D, qq, m, o, dd, du, hh, durcol="dur"):
    raw = np.round(D.peak_raw.fillna(-9) * 100)
    dom = np.where(D.p2.notna() & (D.p2 > 0), D.p1 / D.p2.where(D.p2 > 0, 1), np.inf)
    v = (D.cad.notna() & (D.q >= qq) & (raw >= round((1.3 + m) * 100)) & (raw <= round((2.7 - m) * 100))
         & (dom >= dd) & (D[durcol] >= du) & (D.med_h >= hh))
    if o == "invalid":
        v &= D.octave == 0
    return v


def synthetic():
    cb.rng = np.random.default_rng(20261210)
    for fps in (10, 30):
        for dur in (3, 5, 8):
            for _ in range(150):
                cb.synth(1.8, fps, dur, null=True)
    rows = []
    for fps in (10, 30):
        for dur in (3, 5, 8):
            for smooth in (False, True):
                for _ in range(150):
                    f = cb.rng.uniform(1.4, 2.4)
                    rows.append(row(*cb.synth(f, fps, dur, smooth=smooth), fps, fps=fps, dur=float(dur), smooth=smooth,
                                    f=f))
    S = pd.DataFrame(rows)
    S["err"] = (S.cad - S.f).abs() / S.f
    return S


def waymo():
    diag = pickle.load(open(INPUTS / "lidar/waymo/waymo_diagnostics.pickle", "rb"))
    recs = pd.concat([pd.DataFrame(diag["roles"][r]["records"]) for r in ("training_cross_validation",
                                                                          "untouched_validation_test")])
    man = pd.read_csv(INPUTS / "lidar/waymo/waymo_crossing_speed_manifest.csv")
    man = man.drop_duplicates(["source_id", "prediction_track_id"])[["source_id", "prediction_track_id", "bbox_csv",
                                                                     "fps", "aspect_ratio"]]
    recs["prediction_track_id"] = recs.prediction_track_id.astype(str)
    man["prediction_track_id"] = man.prediction_track_id.astype(str)
    recs = recs.merge(man, on=["source_id", "prediction_track_id"], how="left")
    BB = INPUTS / "lidar/waymo/boxes"
    out, cache = [], {}
    for _, r in recs.iterrows():
        p = str(r.bbox_csv)
        rel = p.split("waymo_processed/")[-1] if "waymo_processed/" in p else None
        f = BB / rel if rel else None
        base = dict(source_id=r.source_id, ref=r.waymo_reference_speed_mps)
        if f is None or not f.exists():
            out.append(dict(base, cad=np.nan, q=0.0, dur=0.0, med_h=np.nan, p1=np.nan, p2=np.nan, octave=0,
                            peak_raw=np.nan))
            continue
        if f not in cache:
            cache[f] = pd.read_csv(f)
        d = cache[f]
        d = d[(d["unique-id"].astype(str) == r.prediction_track_id) & (d["yolo-id"] == 0)].sort_values("frame-count")
        fps = float(r.fps) if np.isfinite(r.fps) else 10.0
        t = d["frame-count"].values / fps
        w = d.width.values * float(r.aspect_ratio)
        h = d.height.values
        dur = t[-1] - t[0] if len(t) else 0.0
        if len(t) < 10:
            out.append(dict(base, cad=np.nan, q=0.0, dur=dur, med_h=np.median(h) if len(h) else np.nan, p1=np.nan,
                            p2=np.nan, octave=0, peak_raw=np.nan))
        else:
            out.append(row(t, w, h, fps, dur=dur, **base))
    return pd.DataFrame(out)


def main():
    S = synthetic()
    W = waymo()
    S.to_csv(remade("step_frequency/synthetic_tracks.csv"), index=False)
    W.to_csv(remade("step_frequency/waymo_tracks.csv"), index=False)
    rows = []
    for qq, m, o, dd, du, hh in itertools.product(QS, MS, OCT, DOMS, DURS, HS):
        r = {"q": round(qq, 2), "m": m, "octave": o, "dom": dd, "dur": du, "h": hh}
        v = valid(S, qq, m, o, dd, du, hh)
        worst, ok, nmin = 0.0, True, 10 ** 9
        for (fps, dur, sm), g in S.groupby(["fps", "dur", "smooth"]):
            if dur < du:
                continue  # not applicable
            gv = g[v.loc[g.index]]
            nmin = min(nmin, len(gv))
            if len(gv) < 10:
                ok = False
                continue
            med = float(gv.err.median())
            worst = max(worst, med)
            ok = ok and med <= 0.02
        r.update(synth_worst_cell_medrelerr=worst, synth_min_valid=nmin, crit1=ok)
        vw = valid(W, qq, m, o, dd, du, hh)
        n = int(vw.sum())
        rho = float(st.spearmanr(W.ref[vw], W.cad[vw])[0]) if n >= 3 else np.nan
        r.update(waymo_n=n, waymo_rho=rho, crit2=bool(n >= 10 and rho >= 0.31))
        rows.append(r)
    L = pd.DataFrame(rows)
    L.to_csv(remade("step_frequency/candidates_synthetic_lidar.csv"), index=False)
    # v1 reproduction check (q only, as in cadence_box.py's synthetic; full v1 validity for Waymo)
    v1s = S[S.q >= Q1].groupby(["fps", "dur", "smooth"]).err.median()
    ref = pd.DataFrame(json.load(open(INPUTS / "step_frequency/first_definition_check.json"))["synthetic"]).set_index(
        ["fps", "dur", "smooth"]).median_relerr
    vw1 = W.cad.notna() & (W.q >= Q1) & (W.dur >= 3) & (W.med_h >= 0.08)
    print("V1-REPRO synth max abs diff", float((v1s - ref).abs().max()), "waymo n", int(vw1.sum()),
          "rho", st.spearmanr(W.ref[vw1], W.cad[vw1])[0])
    print("candidates, criteria 1, 2:", len(L), int(L.crit1.sum()), int(L.crit2.sum()))


if __name__ == "__main__":
    sys.exit(main())

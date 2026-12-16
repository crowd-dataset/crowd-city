"""Step frequency from a track's box sequence (no video), fixed before real data were used.

Signals log(w/h) and log(w), each detrended by a centred 1.0 s moving average; mean of the two
normalised Lomb-Scargle spectra on 0.5 Hz..min(4.5, 0.45 fps); peak = highest interior local maximum in 1.3-2.7 Hz;
octave rule (f/2 >= 1.3 and P(f/2) >= 0.5 P(f) -> f/2); validity: peak/median power >= Q (Q from synthetic nulls at
5% false positives), track >= 3 s, median normalised box height >= 0.08.
Synthetic test: leg-spread width ~ |sin(pi f t)| (amp 0.15-0.35), stride component, height bob, scale trend x0.7-1.5,
+-3% cadence drift, white jitter 2-6% of box height, 5% dropped frames, 10 and 30 fps, 3-8 s, with and without a
constant-velocity Kalman-like smoothing (EMA alpha 0.5) of w,h. Pass: median |rel err| <= 2% per fps x duration.
Waymo test: 193 calibration tracks (10 Hz boxes), Spearman of cadence with lidar speed, recording bootstrap."""
import sys
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import lombscargle
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402

rng = np.random.default_rng(20261210)


def spectrum(t, x, freqs):
    x = x - x.mean()
    if x.std() == 0:
        return np.zeros_like(freqs)
    p = lombscargle(t, x, 2 * np.pi * freqs)
    return p / p.sum()


def detrend(t, x, win=1.0):
    out = np.empty_like(x)
    for i, ti in enumerate(t):
        s = np.abs(t - ti) <= win / 2
        out[i] = x[i] - x[s].mean()
    return out


def cadence(t, w, h, fps):
    fmax = min(4.5, 0.45 * fps)
    freqs = np.arange(0.5, fmax, 0.01)
    P = (spectrum(t, detrend(t, np.log(w / h)), freqs) + spectrum(t, detrend(t, np.log(w)), freqs)) / 2
    band = (freqs >= 1.3) & (freqs <= 2.7)
    loc = np.r_[False, (P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:]), False] & band
    if not loc.any():
        return np.nan, 0.0
    i = np.argmax(np.where(loc, P, -1))
    f = freqs[i]
    if f / 2 >= 1.3:
        j = np.argmin(np.abs(freqs - f / 2))
        if P[j] >= 0.5 * P[i]:
            f, i = freqs[j], j
    return f, P[i] / np.median(P)


def synth(f, fps, dur, null=False, smooth=False):
    n = int(dur * fps)
    t = np.arange(n) / fps
    ph = np.pi * f * t * (1 + rng.uniform(-.03, .03) * t / dur)
    a = 0 if null else rng.uniform(.15, .35)
    scale = np.linspace(1, rng.uniform(.7, 1.5), n)
    h0 = rng.uniform(.1, .4)
    w = h0 * .35 * scale * (1 + a * np.abs(np.sin(ph)) + (0 if null else .05) * np.sin(ph / 2))
    h = h0 * scale * (1 + (0 if null else .01) * np.cos(2 * ph))
    jit = rng.uniform(.02, .06)
    w = w + jit * h * rng.standard_normal(n)
    h = h + jit * h * rng.standard_normal(n)
    if smooth:
        for arr in (w, h):
            for k in range(1, n):
                arr[k] = .5 * arr[k] + .5 * arr[k - 1]
    keep = rng.random(n) > .05
    return t[keep], np.abs(w[keep]) + 1e-4, np.abs(h[keep]) + 1e-4


def main():
    OUT = {}
    # Q from nulls
    nulls = [cadence(*synth(1.8, fps, dur, null=True), fps)[1] for fps in (10, 30) for dur in (3, 5, 8)
             for _ in range(150)]
    Q = float(np.quantile(nulls, .95))
    OUT["Q"] = Q
    rows = []
    for fps in (10, 30):
        for dur in (3, 5, 8):
            for smooth in (False, True):
                for _ in range(150):
                    f = rng.uniform(1.4, 2.4)
                    est, q = cadence(*synth(f, fps, dur, smooth=smooth), fps)
                    rows.append(dict(fps=fps, dur=dur, smooth=smooth, valid=q >= Q, err=abs(est - f) / f))
    sy = pd.DataFrame(rows)
    g = sy[sy.valid].groupby(["fps", "dur", "smooth"]).err.median().rename("median_relerr").to_frame()
    g["valid_rate"] = sy.groupby(["fps", "dur", "smooth"]).valid.mean()
    OUT["synthetic"] = g.reset_index().to_dict("records")
    OUT["synthetic_pass_all_cells"] = bool((g.median_relerr <= .02).all())

    # Waymo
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
    res = []
    cache = {}
    for _, r in recs.iterrows():
        p = str(r.bbox_csv)
        rel = p.split("waymo_processed/")[-1] if "waymo_processed/" in p else None
        f = BB / rel if rel else None
        if f is None or not f.exists():
            res.append(dict(source_id=r.source_id, ref=r.waymo_reference_speed_mps,
                            est=r.algorithm_estimated_speed_mps, status="no_file"))
            continue
        if f not in cache:
            cache[f] = pd.read_csv(f)
        d = cache[f]
        d = d[(d["unique-id"].astype(str) == r.prediction_track_id) & (d["yolo-id"] == 0)].sort_values("frame-count")
        fps = float(r.fps) if np.isfinite(r.fps) else 10.0
        t = d["frame-count"].values / fps
        w = d.width.values * float(r.aspect_ratio)
        h = d.height.values
        dur = t[-1] - t[0] if len(t) else 0
        if len(t) < 10:
            status, cad, q = "short", np.nan, 0
        else:
            cad, q = cadence(t, w, h, fps)
            status = "valid" if (q >= Q and dur >= 3 and np.median(h) >= .08) else ("short" if dur < 3
                                                                                    else ("small" if np.median(h) < .08
                                                                                          else "weak"))
        res.append(dict(source_id=r.source_id, ref=r.waymo_reference_speed_mps, est=r.algorithm_estimated_speed_mps,
                        dur=dur, med_h=np.median(h) if len(h) else np.nan, cad=cad, q=q, status=status))
    wy = pd.DataFrame(res)
    wy.to_csv(remade("step_frequency/first_definition_waymo_tracks.csv"), index=False)
    OUT["waymo_status"] = wy.status.value_counts().to_dict()
    v = wy[wy.status == "valid"]
    OUT["waymo_valid_rate"] = float(len(v) / len(wy))
    OUT["waymo_valid_median_cadence"] = float(v.cad.median()) if len(v) else None
    if len(v) >= 10:
        rho = st.spearmanr(v.ref, v.cad)[0]
        by = {k: g for k, g in v.groupby("source_id")}
        ks = list(by)
        bs = []
        for _ in range(2000):
            s = pd.concat([by[k] for k in rng.choice(ks, len(ks))])
            bs.append(st.spearmanr(s.ref, s.cad)[0])
        OUT["waymo_spearman_cad_ref"] = {"rho": rho, "ci95": np.nanpercentile(bs, [2.5, 97.5]).tolist(),
                                         "n": int(len(v))}
    # all tracks regardless of validity (exploratory): peak frequency vs speed
    a = wy.dropna(subset=["cad"])
    OUT["waymo_all_peaks_spearman"] = {"rho": float(st.spearmanr(a.ref, a.cad)[0]), "n": int(len(a))}
    json.dump(OUT, open(remade("step_frequency/first_definition_check.json"), "w"), indent=1, default=float)
    print(json.dumps(OUT, indent=1, default=float))


if __name__ == "__main__":
    main()

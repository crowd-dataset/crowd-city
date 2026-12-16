"""Spectral features of every track, from which the definition of step frequency is chosen (the criteria were written
before any of this output existed). Second pass over the detection files, with the reader, duration limit, track
joining,
timing helper and rate of first_pass.py (imported from it). Nothing here is an estimator.

Tracks (>= 3 s): every person track (crossers flagged), every bicycle (COCO 1) and motorcycle (3) track, and a random
sample of up to 20 car (2), bus (5) and truck (7) tracks per segment (seeded by the stem) as real-footage nulls.
Per track (columns in COLS): class; v1 cadence and q (frozen cadence_box.cadence); the three highest interior local
maxima of the v1 spectrum in 1.3-2.7 Hz (frequency, power / median power); median power; power at f/2 and 2f of the
top peak (relative to median); whether the v1 octave rule fired; distance of the v1 peak from the band edges;
duration, rows, median box height, median aspect (w/h), sideways and vertical image speed (OLS slope of x and y
centre on time, image widths/heights per s), mean confidence; for persons the rider share (bicycle or motorcycle)
and rider_moto (the same with motorcycle boxes only).
Rider rule (fixed here): a person frame is "riding" if a bicycle or motorcycle box in the same frame overlaps it with
intersection area >= 30 % of the smaller of the two boxes; rider share = riding frames / person frames.
Spectra: for a 1 % random sample of tracks (seeded by stem and track id) the v1 spectrum on the fixed grid
0.50-4.49 Hz (0.01 Hz; NaN above the track's own limit min(4.5, 0.45 fps)) is written to spectra/<stem>.npy, so
the averaged spectrum per class can be formed afterwards.
Per-file results (skip finished files on restart), as first_pass.py. Needs the detection files."""
import glob
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN  # noqa: E402
import first_pass  # noqa: E402
from cadence_box import cadence, detrend, spectrum  # noqa: E402

OUT = RUN / "step_frequency/track_features"
CLASSES = {0: "person", 1: "bicycle", 3: "motorcycle", 2: "car", 5: "bus", 7: "truck"}
SAMPLED = {2, 5, 7}
PER_SEG = 20
GRID = np.round(np.arange(0.5, 4.5, 0.01), 2)
COLS = ["track", "cls", "rule_d", "selected", "dur_s", "rows", "med_h", "med_aspect", "vx", "vy", "conf",
        "rider_share", "rider_moto", "cad_v1", "q_v1", "octave", "f1", "p1", "f2", "p2", "f3", "p3", "pmed", "p_half",
        "p_double", "edge_lo", "edge_hi", "peak_raw"]


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def features(t, w, h, fps):
    fmax = min(4.5, 0.45 * fps)
    freqs = np.arange(0.5, fmax, 0.01)
    P = (spectrum(t, detrend(t, np.log(w / h)), freqs) + spectrum(t, detrend(t, np.log(w)), freqs)) / 2
    med = float(np.median(P)) or 1e-12
    band = (freqs >= 1.3) & (freqs <= 2.7)
    loc = np.r_[False, (P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:]), False] & band
    idx = np.where(loc)[0]
    top = idx[np.argsort(P[idx])[::-1][:3]] if len(idx) else []
    peaks = [(float(freqs[i]), float(P[i] / med)) for i in top] + [(np.nan, np.nan)] * (3 - len(top))
    out = {"pmed": med, "f1": peaks[0][0], "p1": peaks[0][1], "f2": peaks[1][0], "p2": peaks[1][1],
           "f3": peaks[2][0], "p3": peaks[2][1], "octave": 0, "p_half": np.nan, "p_double": np.nan,
           "edge_lo": np.nan, "edge_hi": np.nan, "peak_raw": np.nan}
    if len(top):
        i = top[0]
        f = freqs[i]
        out["peak_raw"] = float(f)
        jh = int(np.argmin(np.abs(freqs - f / 2)))
        out["p_half"] = float(P[jh] / med)
        if 2 * f < fmax:
            out["p_double"] = float(P[int(np.argmin(np.abs(freqs - 2 * f)))] / med)
        if f / 2 >= 1.3 and P[jh] >= 0.5 * P[i]:  # v1 octave rule
            out["octave"] = 1
        out["edge_lo"] = float(f - 1.3)
        out["edge_hi"] = float(2.7 - f)
    full = np.full(len(GRID), np.nan)
    full[: len(freqs)] = P[: len(GRID)]
    return out, full


def boxes_by_frame(d, classes):
    v = d[d["yolo-id"].isin(classes)]
    return {fc: g[["x-center", "y-center", "width", "height"]].to_numpy(float) for fc, g in v.groupby("frame-count")}


def overlap_small(a, B):
    ax0, ax1, ay0, ay1 = a[0] - a[2] / 2, a[0] + a[2] / 2, a[1] - a[3] / 2, a[1] + a[3] / 2
    bx0, bx1 = B[:, 0] - B[:, 2] / 2, B[:, 0] + B[:, 2] / 2
    by0, by1 = B[:, 1] - B[:, 3] / 2, B[:, 1] + B[:, 3] / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    small = np.minimum(a[2] * a[3], B[:, 2] * B[:, 3])
    return iw * ih / np.maximum(small, 1e-12)


def one(args):
    stem, info = args
    dst = f"{OUT}/tracks/{stem}.json"
    if os.path.exists(dst):
        return stem, "skip"
    t0 = time.process_time()
    try:
        stem_fps = int(stem.rsplit("_", 1)[1])
        rate, rsrc = first_pass.rate_of(stem)
        d = first_pass.csvp._read_confidence_filtered(f"{RUN}/detections/{stem}.parquet")
        tv = info.get("time_video") if info else None
        if tv:
            d = first_pass.csvp._limit_detection_duration(d, float(tv), stem_fps)
        rows, spec = [], {}
        if d.height:
            d = first_pass.join_track_pieces(d, stem_fps).filter(pl.col("yolo-id").is_in(list(CLASSES))).to_pandas()
            riders = boxes_by_frame(d, (1, 3))
            motos = boxes_by_frame(d, (3,))
            cross_ids = {str(x) for x in info["ids"]} if info else set()
            sel = {str(x) for x in info["selected"]} if info else set()
            rng = np.random.default_rng(seed_of(stem))
            groups = []
            for (cls, tid), g in d.groupby(["yolo-id", "unique-id"]):
                g = g.sort_values("frame-count").drop_duplicates("frame-count")
                k = g["frame-count"].to_numpy(float)
                if len(k) < 2:
                    continue
                dur = float(first_pass.VT.detection_time(0.0, k[-1], rate) - first_pass.VT.detection_time(0.0, k[0],
                                                                                                          rate))
                tid = str(tid)
                if dur < first_pass.MIN_S and not (cls == 0 and (tid in cross_ids or tid in sel)):
                    continue
                groups.append((int(cls), tid, g, k, dur))
            for cls in SAMPLED:
                mine = [x for x in groups if x[0] == cls]
                if len(mine) > PER_SEG:
                    keep = set(rng.choice(len(mine), PER_SEG, replace=False).tolist())
                    drop = {id(x) for j, x in enumerate(mine) if j not in keep}
                    groups = [x for x in groups if id(x) not in drop]
            for cls, tid, g, k, dur in groups:
                t = np.array([first_pass.VT.detection_time(0.0, x, rate) for x in k])
                h, w = g.height.to_numpy(float), g.width.to_numpy(float)
                x, y = g["x-center"].to_numpy(float), g["y-center"].to_numpy(float)
                rider = rider_m = np.nan
                if cls == 0:
                    hit = hit_m = 0
                    for fc, bx in zip(k, g[["x-center", "y-center", "width", "height"]].to_numpy(float)):
                        B = riders.get(fc)
                        if B is not None and (overlap_small(bx, B) >= 0.30).any():
                            hit += 1
                        B = motos.get(fc)
                        if B is not None and (overlap_small(bx, B) >= 0.30).any():
                            hit_m += 1
                    rider, rider_m = hit / len(k), hit_m / len(k)
                if len(t) >= 10:
                    cad, q = cadence(t, w, h, rate)
                    f, full = features(t, w, h, rate)
                else:
                    cad, q, f, full = np.nan, 0.0, {}, None
                if full is not None and (seed_of(stem, tid, "spec") % 100) == 0:
                    spec[f"{cls}_{tid}"] = full
                rec = {"track": tid, "cls": CLASSES[cls], "rule_d": int(tid in cross_ids), "selected": int(tid in sel),
                       "dur_s": round(dur, 3), "rows": len(t), "med_h": round(float(np.median(h)), 4),
                       "med_aspect": round(float(np.median(w / np.maximum(h, 1e-6))), 4),
                       "vx": float(np.polyfit(t, x, 1)[0]) if len(t) > 2 else np.nan,
                       "vy": float(np.polyfit(t, y, 1)[0]) if len(t) > 2 else np.nan,
                       "conf": float(g.confidence.astype(float).mean()) if "confidence" in g else np.nan,
                       "rider_share": rider, "rider_moto": rider_m, "cad_v1": cad, "q_v1": q, **f}
                rows.append([rec.get(c, np.nan) for c in COLS])
        if spec:
            np.save(f"{OUT}/spectra/{stem}.npy", {"grid": GRID, "spectra": spec}, allow_pickle=True)
        out = {"stem": stem, "loc": info["loc"] if info else None, "rate": rate, "rate_source": rsrc,
               "cols": COLS, "tracks": [[None if isinstance(v, float) and not np.isfinite(v) else
                                         (round(v, 5) if isinstance(v, float) else v) for v in r] for r in rows],
               "cpu_s": round(time.process_time() - t0, 3)}
        with open(dst + ".tmp", "w") as fh:
            json.dump(out, fh, separators=(",", ":"))
        os.replace(dst + ".tmp", dst)
        return stem, "ok"
    except Exception:  # noqa: BLE001
        with open(f"{OUT}/errors/{stem}.txt", "w") as fh:
            fh.write(traceback.format_exc())
        return stem, "error"


def summarise():
    frames = []
    for p in sorted(glob.glob(f"{OUT}/tracks/*.json")):
        r = json.load(open(p))
        if r["tracks"]:
            f = pd.DataFrame(r["tracks"], columns=r["cols"])
            f.insert(0, "stem", r["stem"])
            f.insert(1, "loc", r["loc"])
            f.insert(2, "rate", r["rate"])
            frames.append(f)
    T = pd.concat(frames, ignore_index=True)
    T.to_parquet(f"{OUT}/all_tracks_v2features.parquet", index=False)
    S = T.groupby("cls").agg(tracks=("track", "size"), v1_valid=("q_v1", lambda s: float((s >= first_pass.Q).mean())),
                             octave=("octave", "mean"), rider_share_mean=("rider_share", "mean"))
    S.to_csv(f"{OUT}/class_summary.csv")
    acc, cnt = {}, {}
    for p in glob.glob(f"{OUT}/spectra/*.npy"):
        for key, sp in np.load(p, allow_pickle=True).item()["spectra"].items():
            c = key.split("_", 1)[0]
            ok = np.isfinite(sp)
            acc.setdefault(c, np.zeros(len(GRID)))
            cnt.setdefault(c, np.zeros(len(GRID)))
            acc[c][ok] += sp[ok]
            cnt[c][ok] += 1
    pd.DataFrame({CLASSES[int(c)]: acc[c] / np.maximum(cnt[c], 1) for c in acc}, index=GRID).to_csv(
        f"{OUT}/mean_spectrum_by_class.csv")
    print("SUMMARY", json.dumps({"tracks": len(T), "by_class": T.cls.value_counts().to_dict()}), flush=True)


def main():
    for sub in ("tracks", "errors", "spectra"):
        os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    for p in glob.glob(f"{OUT}/errors/*.txt"):
        os.remove(p)
    ck = first_pass.load_checkpoints()
    redo = set(json.load(open(f"{RUN}/left_out_stems.json")))          # as first_pass.py
    stems = sorted(n[:-8] for n in os.listdir(f"{RUN}/detections") if n.endswith(".parquet") and not n.startswith("."))
    stems = [s for s in stems if s not in redo]
    lim = int(os.environ.get("LIMIT", "0") or 0)
    if lim:
        stems = stems[:lim]
    print(f"start: files {len(stems)}, redo left out {len(redo)}", flush=True)
    n, err, t0 = 0, 0, time.time()
    with Pool(int(os.environ.get("WORKERS", "7"))) as pool:
        for _, st in pool.imap_unordered(one, [(s, ck.get(s)) for s in stems], chunksize=4):
            n += 1
            err += st == "error"
            if n % 500 == 0:
                print(f"{n}/{len(stems)} files ({err} errors) {time.time() - t0:.0f} s", flush=True)
    summarise()
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()

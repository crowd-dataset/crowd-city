"""Step frequency (cadence) of every pedestrian track in the detection files. Needs the detection files (RUN in
paths.py).

Input  RUN/detections (one file per segment), RUN/checkpoints (stored crossing picks: result['ids'] = crossing ids of
       the box rule, 'selected' = road-crossing picks, 'id_bounds'), RUN/surface_labels/manifest/<stem>.json
       (video_fps = exact rate), the mapping.
Rules  as cadence_box.py (Q = 9.809912655253058): confidence >= 0.7, detections limited to the checkpoint's time_video
       and join_track_pieces at the stem's fps, as the pipeline does; person tracks; crossers = ids or selected; others
       kept if >= 3 s. Row times come from the CROWD timing helper (utils/core/box_frames.py); rate = manifest
       video_fps, else the stem's integer (rate_source 'stem', flagged). Segments with a damaged detection file or a
       rate that is only an average are left out (RUN/left_out_stems.json).
Output RUN/step_frequency/first_pass/tracks/<stem>.json (a stem with a file is skipped on restart), then the table of
all tracks and
       locality_summary.csv there, and step_frequency/tracks_v1_crossers.csv.gz and first_pass_summary.json."""
import glob
import json
import os
import pickle
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, RUN, remade  # noqa: E402
from utils.crossing.track_joining import join_track_pieces  # noqa: E402
import utils.analytics.csv_parallel as csvp  # noqa: E402
from utils.core import box_frames  # noqa: E402
from cadence_box import cadence  # noqa: E402

OUT = RUN / "step_frequency/first_pass"

Q = 9.809912655253058
MIN_CONF = 0.7
MIN_S = 3.0
MIN_H = 0.08
VT = box_frames.timing()
csvp._WORKER_MIN_CONFIDENCE = MIN_CONF  # as the worker initialiser sets it (config min_confidence 0.7)


def load_checkpoints():
    ck = {}
    for p in sorted(glob.glob(f"{RUN}/checkpoints/batch_*.pickle")):
        for stem, e in pickle.load(open(p, "rb")).items():
            res = e.get("result") or {}
            key = e.get("key") or (stem, None, None)
            ck[stem] = {"loc": res.get("video_locality_id", key[1]), "time_video": key[2],
                        "ids": [str(x) for x in (res.get("ids") or [])],
                        "selected": [str(x) for x in (e.get("selected") or [])],
                        "id_bounds": {str(k): v for k, v in (res.get("id_bounds") or {}).items()}}
    return ck


def rate_of(stem):
    p = f"{RUN}/surface_labels/manifest/{stem}.json"
    if os.path.exists(p):
        try:
            r = float(json.load(open(p)).get("video_fps") or 0)
            if r > 0:
                return r, "manifest"
        except Exception:  # noqa: BLE001
            pass
    return float(stem.rsplit("_", 1)[1]), "stem"


def one(args):
    stem, info = args
    dst = f"{OUT}/tracks/{stem}.json"
    if os.path.exists(dst):
        return stem, "skip"
    t0 = time.process_time()
    try:
        stem_fps = float(stem.rsplit("_", 1)[1])
        rate, rsrc = rate_of(stem)
        # the pipeline's own reader (type normalisation, confidence filter) and duration limit
        d = csvp._read_confidence_filtered(f"{RUN}/detections/{stem}.parquet")
        tv = info.get("time_video") if info else None
        if tv:
            d = csvp._limit_detection_duration(d, float(tv), stem_fps)
        if d.height == 0:  # empty box file (string schema, no rows): recorded with no tracks
            d = pd.DataFrame(columns=["unique-id", "frame-count", "height", "width", "x-center"])
        else:
            d = join_track_pieces(d, stem_fps).filter(pl.col("yolo-id") == 0).to_pandas()
        cross_ids = set(info["ids"]) if info else set()
        sel = set(info["selected"]) if info else set()
        bounds = info["id_bounds"] if info else {}
        rows, bmatch = [], [0, 0]
        for tid, g in d.groupby("unique-id"):
            tid = str(tid)
            g = g.sort_values("frame-count").drop_duplicates("frame-count")
            k = g["frame-count"].to_numpy(float)
            if tid in bounds:
                bmatch[1] += 1
                bmatch[0] += int(abs(k[0] - bounds[tid][0]) <= 1 and abs(k[-1] - bounds[tid][1]) <= 1)
            t = np.array([VT.detection_time(0.0, x, rate) for x in k])
            dur = float(t[-1] - t[0]) if len(t) else 0.0
            is_c = tid in cross_ids or tid in sel
            if not is_c and dur < MIN_S:
                continue
            h, w, x = g.height.to_numpy(float), g.width.to_numpy(float), g["x-center"].to_numpy(float)
            cad, q = cadence(t, w, h, rate) if len(t) >= 10 else (float("nan"), 0.0)
            mh = float(np.median(h))
            rows.append([tid, int(tid in cross_ids), int(tid in sel), round(dur, 3), len(t), round(mh, 4),
                         None if not np.isfinite(cad) else round(float(cad), 3), round(float(q), 3),
                         int(bool(q >= Q and dur >= MIN_S and mh >= MIN_H)),
                         round(float(np.polyfit(t, x, 1)[0]), 5) if len(t) > 2 else None])
        rec = {"stem": stem, "loc": info["loc"] if info else None, "rate": rate, "rate_source": rsrc,
               "in_checkpoint": bool(info), "id_bounds_match": bmatch, "cpu_s": round(time.process_time() - t0, 3),
               "cols": ["track", "rule_d", "selected", "dur_s", "rows", "med_h", "cad_hz", "q", "valid", "x_slope"],
               "tracks": rows}
        tmp = dst + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        os.replace(tmp, dst)
        return stem, "ok"
    except Exception as e:  # noqa: BLE001
        with open(f"{OUT}/errors/{stem}.txt", "w") as f:
            f.write(traceback.format_exc())
        return stem, f"error {type(e).__name__}"


def summarise(ck, redo):
    mp = pd.read_csv(INPUTS / "localities/mapping.csv", usecols=["id", "locality", "country", "iso3", "continent",
                                                                 "population_locality", "avg_height", "lat", "lon"])
    alltr, runs = [], []
    for p in sorted(glob.glob(f"{OUT}/tracks/*.json")):
        r = json.load(open(p))
        runs.append([r["stem"], r["loc"], r["rate_source"], r["cpu_s"], len(r["tracks"]), *r["id_bounds_match"]])
        for row in r["tracks"]:
            alltr.append([r["stem"], r["loc"], r["rate_source"], *row])
    cols = ["stem", "loc", "rate_source", "track", "rule_d", "selected", "dur_s", "rows", "med_h", "cad_hz", "q",
            "valid", "x_slope"]
    T = pd.DataFrame(alltr, columns=cols)
    T["crosser"] = (T.rule_d == 1) | (T.selected == 1)
    T[T.crosser].to_csv(remade("step_frequency/tracks_v1_crossers.csv.gz"), index=False)
    T.to_parquet(f"{OUT}/all_tracks.parquet", index=False)
    g = []
    for (loc, cr), d in T.groupby(["loc", "crosser"]):
        v = d[d.valid == 1]
        g.append({"loc": loc, "group": "crossers" if cr else "walkers_ge3s", "tracks": len(d), "valid": len(v),
                  "valid_rate": len(v) / len(d) if len(d) else np.nan, "stems": d.stem.nunique(),
                  "mean_cad": v.cad_hz.mean(), "median_cad": v.cad_hz.median(), "sd_cad": v.cad_hz.std(),
                  "valid_manifest_rate": int((v.rate_source == "manifest").sum())})
    L = pd.DataFrame(g).merge(mp, left_on="loc", right_on="id", how="left")
    L.to_csv(f"{OUT}/locality_summary.csv", index=False)
    R_ = pd.DataFrame(runs, columns=["stem", "loc", "rate_source", "cpu_s", "tracks", "bounds_match",
                                     "bounds_checked"])
    summ = {"files_done": len(R_), "errors": len(glob.glob(f"{OUT}/errors/*.txt")), "redo_left_out": len(redo),
            "not_in_checkpoint": int((~R_.stem.isin(list(ck))).sum()), "tracks": len(T),
            "crossers": int(T.crosser.sum()), "crossers_valid": int((T.crosser & (T.valid == 1)).sum()),
            "walkers_ge3s": int((~T.crosser).sum()), "walkers_valid": int(((~T.crosser) & (T.valid == 1)).sum()),
            "rate_source_stem_files": int((R_.rate_source == "stem").sum()),
            "id_bounds_match": [int(R_.bounds_match.sum()), int(R_.bounds_checked.sum())],
            "cpu_hours": float(R_.cpu_s.sum() / 3600), "localities": int(T["loc"].nunique())}
    json.dump(summ, open(remade("step_frequency/first_pass_summary.json"), "w"), indent=1)
    print("SUMMARY", json.dumps(summ), flush=True)


def main():
    os.makedirs(f"{OUT}/tracks", exist_ok=True)
    os.makedirs(f"{OUT}/errors", exist_ok=True)
    for p in glob.glob(f"{OUT}/errors/*.txt"):
        os.remove(p)  # errors are retried on restart
    ck = load_checkpoints()
    redo = set(json.load(open(f"{RUN}/left_out_stems.json")))
    stems = sorted(os.path.basename(p)[:-8] for p in glob.glob(f"{RUN}/detections/*.parquet"))
    todo = [(s, ck.get(s)) for s in stems if s not in redo]
    limit = int(os.environ.get("LIMIT", "0") or 0)
    if limit:
        todo = todo[:limit]
    done = sum(os.path.exists(f"{OUT}/tracks/{s}.json") for s, _ in todo)
    print(f"start: files {len(stems)}, redo left out {len(redo & set(stems))}, checkpoint stems {len(ck)}, "
          f"to do {len(todo)}, already done {done}", flush=True)
    n = ok = err = 0
    t0 = time.time()
    with Pool(int(os.environ.get("WORKERS", "7"))) as pool:
        for stem, st in pool.imap_unordered(one, todo, chunksize=4):
            n += 1
            ok += st == "ok"
            err += st.startswith("error")
            if n % 500 == 0:
                print(f"{n}/{len(todo)} files ({ok} new, {err} errors) {time.time() - t0:.0f} s", flush=True)
    print(f"files finished: {n}, new {ok}, errors {err}", flush=True)
    summarise(ck, redo)
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()

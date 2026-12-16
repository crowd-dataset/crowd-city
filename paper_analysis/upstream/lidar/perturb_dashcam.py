"""Whole-video perturbations (perturbation.py) on a sample of the dashcam crossings. Needs the detection files.

Sample: dashcam_sample.py (drawn before any perturbed value was seen): 3,902 segments, 21,441 crossings, 286
localities.
All reliable crossings of a drawn segment are used; the within-video context is the segment's real one.

Loading (variant chosen in the test mode by exact reproduction of speed_P): see LOADERS.
Modes:  python perturb_dashcam.py test N    -> reproduction of speed_P on N segments for each loader, prints a table
        python perturb_dashcam.py run       -> one file per segment (restart-safe), then dashcam_perturbed.csv.gz
"""
from pathlib import Path
import glob
import json
import os
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, RUN, remade  # noqa: E402

OUT = RUN / "perturbation"
ASPECT = 16.0 / 9.0
PIPE_MODEL = INPUTS / "lidar/waymo/crowd_waymo_pipeline_model.json"


def load_checkpoints():
    ck = {}
    for p in sorted(glob.glob(f"{RUN}/checkpoints/batch_*.pickle")):
        for stem, e in pickle.load(open(p, "rb")).items():
            key = e.get("key") or (stem, None, None)
            ck[stem] = key[2]
    return ck


def load_rows(stem, tv, loader):
    import polars as pl
    import utils.analytics.csv_parallel as csvp
    import utils.crossing.metrics as M
    from utils.crossing.track_joining import join_track_pieces
    fps = float(stem.rsplit("_", 1)[1])
    path = f"{RUN}/detections/{stem}.parquet"
    if loader == "raw":
        d = pl.read_parquet(path).drop_nulls(["unique-id", "frame-count"])
        d = d.with_columns(pl.col("unique-id").cast(pl.Float64).cast(pl.Int64),
                           pl.col("yolo-id").cast(pl.Float64).cast(pl.Int64))
    else:
        csvp._WORKER_MIN_CONFIDENCE = 0.7
        d = csvp._read_confidence_filtered(path)
        if tv:
            d = csvp._limit_detection_duration(d, float(tv), fps)
        if loader == "joined" and d.height:
            d = join_track_pieces(d, fps)
    return M.bbox_rows_from_polars(d) if d.height else [], fps


def one(args):
    stem, tracks, tv, loader, perts, dst = args
    if dst and os.path.exists(dst):
        return stem, "skip", None
    try:
        import utils.crossing.metrics as M
        from perturbation import video_estimates
        if not M._SPEED_MODEL:
            M.load_tuned_pipeline_model(PIPE_MODEL)
            assert M._SPEED_MODEL, "frozen model not loaded"
        rows, fps = load_rows(stem, tv, loader)
        t0 = time.time()
        res = video_estimates(rows, fps, ASPECT, stem, perts, want=[M.normalise_id(t) for t in tracks],
                              solo=(0.95, 1.05) if len(perts) > 1 else ())
        out = {"stem": stem, "loader": loader, "seconds": time.time() - t0,
               "rows": [{"track": t, "kind": k, "value": v, "est": e, "status": s, "x": x}
                        for (k, v), o in res.items() for t, (e, s, x) in o.items()]}
        if dst:
            with open(dst + ".tmp", "w") as f:
                json.dump(out, f)
            os.replace(dst + ".tmp", dst)
        return stem, "ok", out
    except Exception:  # noqa: BLE001
        if dst:
            with open(f"{OUT}/errors/{stem}.txt", "w") as f:
                f.write(traceback.format_exc())
        return stem, "error", traceback.format_exc()


def sample():
    """Segments drawn by dashcam_sample.py; all reliable crossings (valid == 1) of each."""
    P = pd.read_csv(INPUTS / "crossings/picks_name_rate.csv.gz", dtype={"track": str})
    P = P[(P.valid == 1)]
    keep = pd.read_csv(INPUTS / "lidar/dashcam_sample.csv.gz")
    S = P.merge(keep[["segment", "locality_id"]], on="segment")
    assert len(S) == keep.n_tracks.sum(), (len(S), keep.n_tracks.sum())
    return S


def main():
    from multiprocessing import Pool
    from perturbation import PERTURBATIONS
    mode = sys.argv[1]
    ck = load_checkpoints()
    S = sample()
    tr = S.groupby("segment").track.apply(list).to_dict()
    sp = {(r.segment, str(r.track)): r.speed_P for r in S.itertuples()}
    print(f"sample: segments {len(tr)}, tracks {len(S)}, localities {S.locality_id.nunique()}", flush=True)
    if mode == "test":
        n = int(sys.argv[2])
        rng = np.random.default_rng(1)
        stems = list(rng.choice(sorted(tr), n, replace=False))
        import utils.crossing.metrics as M
        for loader in ("joined", "filtered", "raw"):
            diffs, secs = [], []
            for s in stems:
                _, st, o = one((s, tr[s], ck.get(s), loader, [("none", 1.0)], None))
                if st != "ok":
                    print(loader, s, st, str(o)[-500:])
                    continue
                secs.append(o["seconds"])
                for r in o["rows"]:
                    diffs.append(abs(r["est"] - sp[(s, M.normalise_id(r["track"]))]) if r["est"] == r["est"]
                                 else np.nan)
            d = np.array(diffs, float)
            print(f"test {loader}: tracks {len(d)}, nan {np.isnan(d).sum()}, exact(<1e-4) {(d < 1e-4).sum()}, "
                  f"median |diff| {np.nanmedian(d):.4f}, seconds per segment (1 pass) {np.mean(secs):.1f}", flush=True)
        return
    loader = os.environ.get("LOADER", "raw")  # raw parquet reproduces speed_P exactly (test: 26/26)
    os.makedirs(f"{OUT}/stems", exist_ok=True)
    os.makedirs(f"{OUT}/errors", exist_ok=True)
    for p in glob.glob(f"{OUT}/errors/*.txt"):
        os.remove(p)
    todo = [(s, t, ck.get(s), loader, PERTURBATIONS, f"{OUT}/stems/{s}.json") for s, t in sorted(tr.items())]
    if int(os.environ.get("LIMIT", "0") or 0):
        todo = todo[: int(os.environ["LIMIT"])]
    t0, n, err = time.time(), 0, 0
    with Pool(int(os.environ.get("WORKERS", "7"))) as pool:
        for stem, st, _ in pool.imap_unordered(one, todo, chunksize=1):
            n += 1
            err += st == "error"
            if n % 100 == 0:
                print(f"{n}/{len(todo)} ({err} errors) {time.time() - t0:.0f} s", flush=True)
    rows = []
    for p in glob.glob(f"{OUT}/stems/*.json"):
        r = json.load(open(p))
        for x in r["rows"]:
            x["segment"] = r["stem"]
            x["speed_P"] = sp.get((r["stem"], str(x["track"])))
            rows.append(x)
    T = pd.DataFrame(rows)
    X = pd.DataFrame([v if v is not None else [np.nan] * 12 for v in T.pop("x")]).add_prefix("f")
    T = pd.concat([T, X], axis=1)
    T.to_csv(remade("lidar/dashcam_perturbed.csv.gz"), index=False)
    print(f"done: rows {len(T)}, segments {T.segment.nunique()}, errors {err}, {time.time() - t0:.0f} s", flush=True)
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()

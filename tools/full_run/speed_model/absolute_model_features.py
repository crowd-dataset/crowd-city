"""R: the inputs of the speed model for every crossing with a reliable speed, recomputed at its frame rate with the
repository's own report function (utils/crossing/metrics.py, as crossings/exact_rate_replay.py), and the production
estimate from them (control: equal to the stored speed).

  absolute_model_features.py LIMIT_CHUNKS WORKERS      (0 = all; restart-safe per chunk of 100 segments)

Reads INPUTS/crossings/reliable_crossings.csv.gz (segment, track, fps) and RUN/detections/<segment>.parquet; writes
OUTPUT/speed_model/feature_chunks/c*.csv.gz and, when all chunks are there, OUTPUT/speed_model/features.csv.gz
(segment, track, est = production estimate, proxy = compensated robust speed proxy, status)."""
import csv
import gzip
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path
for k in ("OMP_NUM_THREADS", "POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, OUTPUT, REPO, RUN  # noqa: E402
os.chdir(REPO)
CHUNK = 100
COLS = ["prediction_track_id", "speed_status", "estimated_crossing_speed_mps", "compensated_robust_speed_proxy_mps"]
KEEP = {}


def init():
    global M
    import polars as pl
    import utils.crossing.metrics as M
    orig = M.load_bbox_csv
    M.load_bbox_csv = lambda p: M.bbox_rows_from_polars(pl.read_parquet(p)) if str(p).endswith(".parquet") else orig(p)
    M.write_dict_csv = lambda path, rows, *a, **k: KEEP.__setitem__(os.path.basename(str(path)), rows)
    M.load_tuned_pipeline_model(INPUTS / "lidar/waymo/crowd_waymo_pipeline_model.json")
    assert M._SPEED_MODEL, "speed model not loaded"


def one(s):
    try:
        KEEP.clear()
        bad = []
        M.analyse_crowd_sources([{"source_id": s["stem"], "bbox_csv": s["path"], "fps": s["fps"],
                                  "aspect_ratio": 16 / 9, "locality": "", "state": "", "country": "",
                                  "crossing_track_ids": s["ids"]}], RUN / f"scratch/{os.getpid()}", True, bad.append)
        T = KEEP.get("crowd_crossing_speed_tracks.csv") or []
        rows = [[s["stem"]] + [t.get(c) for c in COLS] for t in T]
        return rows or [[s["stem"], "", "NO_ROWS", ";".join(bad)[:300], ""]]
    except Exception:
        return [[s["stem"], "", "ERROR", traceback.format_exc()[-300:], ""]]


def main(limit, workers):
    out = OUTPUT / "speed_model" / "feature_chunks"
    out.mkdir(parents=True, exist_ok=True)
    S = {}
    for r in csv.DictReader(gzip.open(INPUTS / "crossings/reliable_crossings.csv.gz", "rt")):
        S.setdefault(r["segment"], dict(stem=r["segment"], fps=float(r["fps"]), ids=[],
                                        path=str(RUN / "detections" / f"{r['segment']}.parquet")))["ids"].append(
            r["track"])
    todo = sorted((s for s in S.values() if os.path.exists(s["path"])), key=lambda s: s["stem"])
    chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
    print("segments", len(S), "with detections", len(todo), "chunks", len(chunks), flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(workers, init) as p:
        for i, ch in enumerate(chunks[:limit or None]):
            f = out / f"c{i:04d}.csv.gz"
            if f.exists():
                continue
            with gzip.open(f"{f}.part", "wt", newline="") as h:
                w = csv.writer(h)
                w.writerow(["segment"] + COLS)
                for rows in p.imap_unordered(one, ch):
                    w.writerows(rows)
            os.replace(f"{f}.part", f)
            print("chunk", i + 1, "of", len(chunks), round(time.time() - t0), "s", flush=True)
    files = sorted(out.glob("c*.csv.gz"))
    if len(files) == len(chunks):
        import pandas as pd
        d = pd.concat([pd.read_csv(f, dtype={"prediction_track_id": str}) for f in files])
        d = d.rename(columns={"prediction_track_id": "track", "estimated_crossing_speed_mps": "est",
                              "compensated_robust_speed_proxy_mps": "proxy", "speed_status": "status"})
        d[["segment", "track", "est", "proxy", "status"]].to_csv(OUTPUT / "speed_model/features.csv.gz", index=False)
        print("features of", len(d), "tracks written", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    main(int(sys.argv[1]), int(sys.argv[2]))

"""Recompute the whole-track crossing speeds at the exact frame rate. Crossings are those already selected. Every
segment
with a pick whose rate in the file name differs from the video's exact rate (surface-label manifest, video_fps) is run
twice through the repository's own report function (utils/crossing/metrics.py): 'name' (control: must equal the stored
values) and 'exact'. Needs the detection files. Usage: exact_rate_replay.py LIMIT WORKERS (LIMIT 0 = all)"""
import csv
import gzip
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path
for k in ("OMP_NUM_THREADS", "POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, REPO, RUN, remade  # noqa: E402
os.chdir(REPO)


def init():
    global M
    import polars as pl
    import utils.crossing.metrics as M
    orig = M.load_bbox_csv
    M.load_bbox_csv = lambda p: M.bbox_rows_from_polars(pl.read_parquet(p)) if str(p).endswith(".parquet") else orig(p)
    M.write_dict_csv = lambda path, rows, *a, **k: KEEP.__setitem__(os.path.basename(str(path)), rows)
    M.load_tuned_pipeline_model(INPUTS / "lidar/waymo/crowd_waymo_pipeline_model.json")
    assert M._SPEED_MODEL, "speed model not loaded"


KEEP = {}


def one(s):
    out = []
    try:
        for kind, fps in (("name", s["name"]), ("exact", s["exact"])):
            KEEP.clear()
            bad = []
            M.analyse_crowd_sources([{"source_id": s["stem"], "bbox_csv": s["path"], "fps": fps, "aspect_ratio": 16 /
                                      9, "locality": s["locality"], "state": s["state"], "country": s["country"],
                                      "crossing_track_ids": s["ids"]}], RUN / f"scratch/{os.getpid()}", True,
                                    bad.append)
            T = KEEP.get("crowd_crossing_speed_tracks.csv") or KEEP.get(
                "crowd_crossing_relative_motion_tracks.csv") or []
            for t in T:
                out.append([s["stem"], kind, fps, t.get("prediction_track_id"), t.get("speed_status"),
                            t.get("estimated_crossing_speed_mps"), t.get("duration_seconds"),
                            t.get("speed_uncertainty_mps"), t.get("median_height")])
            if not T:
                out.append([s["stem"], kind, fps, "", "NO_ROWS", (";".join(bad) + "|" + ",".join(KEEP))[:300], "", "",
                            ""])
    except Exception:
        out.append([s["stem"], "error", "", "", "ERROR", traceback.format_exc()[-300:], "", "", ""])
    return out


if __name__ == "__main__":
    limit, workers = int(sys.argv[1]), int(sys.argv[2])
    rate = {r["stem"]: float(r["video_fps"]) for r in csv.DictReader(gzip.open(INPUTS / "footage/frame_rates.csv.gz",
                                                                               "rt")) if r["video_fps"]}
    S, norate = {}, set()
    for r in csv.DictReader(gzip.open(INPUTS / "crossings/picks_name_rate.csv.gz", "rt")):
        st = r["segment"]
        n = float(st.rsplit("_", 1)[1])
        if st not in rate:
            norate.add(st)
            continue
        if abs(n / rate[st] - 1) < 1e-9:
            continue
        S.setdefault(st, dict(stem=st, name=n, exact=rate[st], path=f"{RUN}/detections/{st}.parquet",
                              locality=r["locality"], state=r["state"], country=r["country"],
                              ids=[]))["ids"].append(r["track"])
    miss = {s for s in S if not os.path.exists(S[s]["path"])}
    print("segments", len(S), "picks", sum(len(s["ids"]) for s in S.values()), "pick segments without a rate",
          len(norate), "no file", len(miss), flush=True)
    todo = sorted((s for s in S.values() if s["stem"] not in miss), key=lambda s: -abs(s["name"] / s["exact"] -
                                                                                       1))[:limit or None]
    t0 = time.time()
    dst = remade("crossings/exact_rate_replay.csv.gz")
    with gzip.open(f"{dst}.part", "wt", newline="") as h, get_context("spawn").Pool(workers, init) as p:
        w = csv.writer(h)
        w.writerow("segment kind fps track status speed duration_s uncertainty median_height".split())
        for i, rows in enumerate(p.imap_unordered(one, todo), 1):
            w.writerows(rows)
            if i % 200 == 0 or i == len(todo):
                print(i, "of", len(todo), round(time.time() - t0), "s", flush=True)
    os.replace(f"{dst}.part", dst)

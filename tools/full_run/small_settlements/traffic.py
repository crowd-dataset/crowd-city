"""Motor traffic per segment from the box files: vehicles per minute of footage (exploratory covariate, added after
both protocols of the small-settlement extension).

A vehicle is a tracked box (unique-id >= 0) of COCO class car (2), motorcycle (3), bus (5) or truck (7) (the class
seen in most of its frames; ties to the lower class number), seen in at
least half a second of frames and at least once with confidence >= MIN_CONFIDENCE (the main analysis's min_confidence).
The filming car's own bonnet, when detected, is a track whose box reaches the bottom of the frame (median bottom edge
>= 0.97), is wide (median width >= 0.35) and lasts at least 30 % of the segment's frames: such tracks are left out and
counted. Only frames within the segment's mapped duration are read (frame rate = the whole number in the file name).

    python -m tools.full_run.small_settlements.traffic --segments FILE[,FILE] --boxes DIR[,DIR] --out FILE \
        [--workers N]

--segments: the segment tables of the box-only pass (columns stem, sample, locality_id, duration_s); --boxes: folders
holding <stem>.parquet or <stem>.csv. Output: one row per segment (COLUMNS).
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

for _k in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

CLASSES = {2: "cars", 3: "motorcycles", 5: "buses", 7: "trucks"}
MIN_CONFIDENCE = 0.7
MIN_SECONDS = 0.5
EGO = {"bottom": 0.97, "width": 0.35, "share": 0.30}
COLUMNS = ["segment", "sample", "locality_id", "duration_s", *CLASSES.values(), "vehicles", "ego_tracks",
           "vehicles_per_min", "status"]


def count(job):
    try:
        return _count(job)
    except Exception as error:  # noqa: BLE001
        return {"segment": job[0], "sample": job[1], "locality_id": job[2], "duration_s": job[3],
                "status": f"error: {type(error).__name__}"}


def _count(job):
    stem, sample, loc, duration, folders = job
    row = {"segment": stem, "sample": sample, "locality_id": loc, "duration_s": duration}
    path = next((Path(f) / f"{stem}{ext}" for f in folders for ext in (".parquet", ".csv")
                 if (Path(f) / f"{stem}{ext}").exists()), None)
    if path is None:
        return {**row, "status": "no box file"}
    fps = float(stem.rsplit("_", 1)[1])
    last = duration * fps
    cols = ["yolo-id", "unique-id", "frame-count", "y-center", "height", "width", "confidence"]
    lf = pl.scan_parquet(path) if path.suffix == ".parquet" else pl.scan_csv(path)
    lf = lf.select([pl.col(c).cast(pl.Float64, strict=False) for c in cols])      # some files store text columns
    d = lf.filter(pl.col("yolo-id").is_in([float(k) for k in CLASSES]) & (pl.col("unique-id") >= 0)
                  & (pl.col("frame-count") <= last)).collect()
    frames = min(last, float(lf.select(pl.col("frame-count").max()).collect().item() or 0))
    if d.height == 0:
        return {**row, **{c: 0 for c in CLASSES.values()}, "vehicles": 0, "ego_tracks": 0, "vehicles_per_min": 0.0,
                "status": "ok"}
    by = d.group_by(["unique-id", "yolo-id"]).len()
    cls = (by.sort(["unique-id", "len", "yolo-id"], descending=[False, True, False])
           .group_by("unique-id", maintain_order=True).first().select(["unique-id", pl.col("yolo-id").alias("cls")]))
    t = (d.group_by("unique-id").agg(pl.col("frame-count").n_unique().alias("n"),
                                     (pl.col("y-center") + pl.col("height") / 2).median().alias("bottom"),
                                     pl.col("width").median().alias("width"),
                                     pl.col("confidence").max().alias("conf")).join(cls, on="unique-id")).to_pandas()
    ego = (t.bottom >= EGO["bottom"]) & (t.width >= EGO["width"]) & (t.n >= EGO["share"] * max(frames, 1))
    keep = t[~ego & (t.n >= MIN_SECONDS * fps) & (t.conf >= MIN_CONFIDENCE)]
    counts = {name: int((keep.cls.astype(int) == k).sum()) for k, name in CLASSES.items()}
    n = sum(counts.values())
    return {**row, **counts, "vehicles": n, "ego_tracks": int(ego.sum()), "vehicles_per_min": n / (duration / 60),
            "status": "ok"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--segments", required=True)
    p.add_argument("--boxes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    seg = pd.concat([pd.read_csv(f, dtype={"stem": str}) for f in a.segments.split(",")], ignore_index=True)
    folders = a.boxes.split(",")
    jobs = [(r.stem, r.sample, int(r.locality_id), float(r.duration_s), folders) for r in seg.itertuples()]
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(count, jobs, chunksize=4)):
            rows.append(r)
            if i % 2000 == 0:
                print(i, len(jobs), flush=True)
    pd.DataFrame(rows, columns=COLUMNS).sort_values("segment").to_csv(a.out, index=False)
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()

"""Box-only pass of the small-settlement extension (docs/protocol_small_settlements.md): for every segment, the
pedestrians counted by the box rule and the step frequency of every person track, from the box file alone, with the
production code of the main analysis (utils/analytics/csv_parallel.py for the box rule, utils/step_frequency/ for
step frequency and its validity rule v2). New segments and the main sample go through the same steps: box files in
CSV are first converted to Parquet with the converter of the main analysis, then read by its reader.

    python -m tools.full_run.small_settlements.box_pass main-segments --checkpoints DIR --mapping MAPPING \
        --tracks DIR --out FILE
    python -m tools.full_run.small_settlements.box_pass new-segments --selection FILE --out FILE
    python -m tools.full_run.small_settlements.box_pass run --segments FILE --boxes DIR --out DIR --model JSON
                       [--rate name|production --manifest DIR] [--localities ID,ID] [--workers N]
    python -m tools.full_run.small_settlements.box_pass merge --segments FILE --out DIR --table FILE

main-segments: the segments of the main analysis's step-frequency pass (one result file per segment in --tracks),
with the duration limit and box-rule ids stored in its checkpoints. new-segments: the selected new segments that
have a box file. run: one JSON per segment in OUT/segments/ (finished segments are skipped on a restart). merge: one
row per person track (TRACK_COLUMNS). The frame rate is the whole number in the box file's name (--rate name, the
protocol's choice); --rate production uses the exact rate of the manifest where there is one, as the main analysis
did, and is meant for the regression test only. The box rule always uses the name rate, as in the main analysis.

The config file of the code folder must be the one of the main analysis (min_confidence, boundaries); the speed
model (--model) is the frozen Waymo calibration, whose crossing parameters the box rule uses.
"""
import argparse
import json
import os
import pickle
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

for _k in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")    # one thread per process (as in the main analysis's pass)

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import polars as pl  # noqa: E402

from utils.analytics import csv_parallel  # noqa: E402
from utils.analytics.parquet_store import _convert_one  # noqa: E402
from utils.core import common  # noqa: E402
from utils.crossing import metrics as crossing_metrics  # noqa: E402
from utils.step_frequency import definitions  # noqa: E402
from utils.step_frequency.tracks import COLUMNS, PERSON, read_segment, segment_tracks  # noqa: E402

SEGMENT_COLUMNS = ["stem", "sample", "set", "locality_id", "iso3", "video", "start", "duration_s", "channel",
                   "time_of_day", "upload_year"]
TRACK_COLUMNS = ["segment", "sample", "set", "video", "track", "locality_id", "iso3", "channel", "duration_s",
                 "median_box_height", "frame_rate", "rate_source", "pedestrians_per_min", "time_of_day",
                 "upload_year", "step_frequency_hz", "quality", "valid", "rider", "box_rule_crosser"]


def name_rate(stem):
    return float(stem.rsplit("_", 1)[1])


# ----------------------------------------------------------------------------------------------- segment lists
def _mapping_segments(mapping_path):
    from tools.full_run.small_settlements.selection import segments_of
    m = pd.read_csv(mapping_path)
    seg = segments_of(m).merge(m[["id", "iso3"]].rename(columns={"id": "locality_id"}), on="locality_id")
    seg["key"] = seg.video + "_" + seg.start.astype(str)
    return seg.drop_duplicates("key").set_index("key")


def main_segments(args):
    """Main sample: stems of the main analysis's step-frequency pass, duration limit and box ids from checkpoints."""
    stems = sorted(p.stem for p in Path(args.tracks).glob("*.json"))
    ck = {}
    for path in sorted(Path(args.checkpoints).glob("batch_*.pickle")):
        for stem, entry in pickle.loads(path.read_bytes()).items():
            result = entry.get("result") or {}
            key = entry.get("key") or (stem, None, None)
            ck[stem] = {"loc": result.get("video_locality_id", key[1]), "seconds": key[2],
                        "ids": [str(x) for x in (result.get("ids") or [])],
                        "selected": [str(x) for x in (entry.get("selected") or [])]}
    seg = _mapping_segments(args.mapping)
    rows, stored = [], {}
    for stem in stems:
        info = ck.get(stem)
        key = stem.rsplit("_", 1)[0]
        meta = seg.loc[key] if key in seg.index else None
        rows.append({"stem": stem, "sample": "main", "set": "main",
                     "locality_id": int(info["loc"]) if info and info["loc"] is not None else
                     (int(meta.locality_id) if meta is not None else -1),
                     "iso3": meta.iso3 if meta is not None else "", "video": key.rsplit("_", 1)[0],
                     "start": int(key.rsplit("_", 1)[1]),
                     "duration_s": float(info["seconds"]) if info and info["seconds"] else
                     (float(meta.duration_s) if meta is not None else 0.0),
                     "channel": meta.channel if meta is not None else "",
                     "time_of_day": int(meta.time_of_day) if meta is not None else -1,
                     "upload_year": int(meta.upload_year) if meta is not None else -1})
        if info:
            stored[stem] = {"ids": info["ids"], "selected": info["selected"]}
    out = Path(args.out)
    pd.DataFrame(rows, columns=SEGMENT_COLUMNS).to_csv(out, index=False)
    out.with_name(out.name.replace(".csv.gz", "") + "_stored_ids.json").write_text(json.dumps(stored))
    print(f"main segments {len(rows)}, with checkpoint {len(stored)}, without mapping row "
          f"{sum(r['iso3'] == '' for r in rows)}")


def new_segments(args):
    s = pd.read_csv(args.selection)
    s = s[s.has_box_file].copy()
    s["sample"] = "new"
    s[SEGMENT_COLUMNS].to_csv(args.out, index=False)
    print(f"new segments {len(s)}")


# ----------------------------------------------------------------------------------------------- the pass
_MAPPING = None


def _init(model_path):
    global _MAPPING
    crossing_metrics.load_tuned_pipeline_model(model_path)
    if not crossing_metrics.metric_speed_is_qualified():
        raise SystemExit(f"The speed model {model_path} did not load as a qualified model.")
    _MAPPING = pl.read_csv(common.get_configs("mapping"))      # as analysis.py reads it
    csv_parallel.initialise_csv_worker(
        _MAPPING, dict(crossing_metrics.tuned_crossing_parameters()), float(common.get_configs("min_confidence")),
        float(common.get_configs("boundary_left")), float(common.get_configs("boundary_right")),
        dict(crossing_metrics._PIPELINE_MODEL), dict(crossing_metrics._SPEED_MODEL))
    # only the box rule: the road-surface rule needs video and is not part of this pass
    csv_parallel._WORKER_CROSSING_RULE = "detector"


def _rate(stem, mode, manifest):
    if mode == "production" and manifest:
        path = Path(manifest) / f"{stem}.json"
        if path.exists():
            rate = float(json.loads(path.read_text()).get("video_fps") or 0)
            if rate > 0:
                return rate, "manifest"
    return name_rate(stem), "name"


def _parquet_of(stem, boxes, work):
    """The box file as Parquet: as it is, or converted from CSV with the main analysis's converter."""
    pq = Path(boxes) / f"{stem}.parquet"
    if pq.exists():
        return pq
    target = Path(work) / "parquet" / f"{stem}.parquet"
    if not target.exists():
        _convert_one(str(Path(boxes) / f"{stem}.csv"), str(target), "zstd", 100_000)
    return target


def one(job):
    seg, boxes, out, mode, manifest = job
    stem = seg["stem"]
    path = Path(out) / "segments" / f"{stem}.json"
    if path.exists():
        return stem, "skipped", 0.0
    t0 = time.time()
    try:
        source = _parquet_of(stem, boxes, out)
        fps = name_rate(stem)
        task = {"file_path": str(source), "file_name": source.name, "filename_no_ext": stem,
                "video_id": seg["video"], "start_index": int(seg["start"]), "fps": fps,
                "video_locality_id": int(seg["locality_id"]), "time_video": float(seg["duration_s"]),
                "is_bbox_stream": True}
        result = csv_parallel.process_csv_task(task)
        if result.get("status") != "ok":
            raise RuntimeError(result.get("message"))
        ids = [str(x) for x in result.get("ids") or []]
        rate, source_kind = _rate(stem, mode, manifest)
        detections = read_segment(source, float(seg["duration_s"]), fps)
        rows = segment_tracks(detections, stem, rate, ids, (), classes=(PERSON,))
        record = {"stem": stem, "rate": rate, "rate_source": source_kind,
                  "persons": int((result.get("metric_counts") or {}).get("persons", 0)),
                  "duration_s": float(seg["duration_s"]), "box_rule_ids": ids, "tracks": rows,
                  "seconds": round(time.time() - t0, 2)}
        part = path.with_suffix(".part")
        part.write_text(json.dumps(record, default=lambda v: v.item()))
        part.replace(path)
        return stem, "ok", time.time() - t0
    except Exception:  # noqa: BLE001
        (Path(out) / "errors").mkdir(exist_ok=True)
        (Path(out) / "errors" / f"{stem}.txt").write_text(traceback.format_exc())
        return stem, "error", time.time() - t0


def run(args):
    out = Path(args.out)
    (out / "segments").mkdir(parents=True, exist_ok=True)
    (out / "parquet").mkdir(parents=True, exist_ok=True)
    seg = pd.read_csv(args.segments, dtype={"stem": str, "video": str})
    if args.localities:
        seg = seg[seg.locality_id.isin([int(x) for x in args.localities.split(",")])]
    jobs = [(r, args.boxes, str(out), args.rate, args.manifest) for r in seg.to_dict("records")]
    t0, done = time.time(), {"ok": 0, "skipped": 0, "error": 0}
    with Pool(args.workers, initializer=_init, initargs=(args.model,)) as pool:
        for i, (stem, status, _) in enumerate(pool.imap_unordered(one, jobs, chunksize=2), 1):
            done[status] += 1
            if i % 500 == 0 or i == len(jobs):
                print(f"{time.strftime('%H:%M:%S')} {i}/{len(jobs)} {done} {time.time() - t0:.0f} s", flush=True)
    print(f"run done: {done}, wall {time.time() - t0:.0f} s")
    if done["error"]:
        sys.exit(1)


# ----------------------------------------------------------------------------------------------- the table
def merge(args):
    seg = pd.read_csv(args.segments, dtype={"stem": str, "video": str}).set_index("stem")
    frames, missing = [], 0
    for stem in seg.index:
        path = Path(args.out) / "segments" / f"{stem}.json"
        if not path.exists():
            missing += 1
            continue
        r = json.loads(path.read_text())
        if not r["tracks"]:
            continue
        t = pd.DataFrame(r["tracks"], columns=COLUMNS)
        s = seg.loc[stem]
        minutes = r["duration_s"] / 60 if r["duration_s"] else float("nan")
        t = t.assign(stem=stem, loc=s.locality_id, rate=r["rate"], rate_source=r["rate_source"],
                     pedestrians_per_min=r["persons"] / minutes if minutes else float("nan"))
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    t = t[t.cls == "person"]
    valid, kept = definitions.validity(t, "v2")
    s = seg.reindex(t.stem)
    table = pd.DataFrame({
        "segment": t.stem.values, "sample": s["sample"].values, "set": s["set"].values, "video": s.video.values,
        "track": t.track.values, "locality_id": t["loc"].values, "iso3": s.iso3.values, "channel": s.channel.values,
        "duration_s": t.dur_s.values, "median_box_height": t.med_h.values, "frame_rate": t.rate.values,
        "rate_source": t.rate_source.values, "pedestrians_per_min": t.pedestrians_per_min.values,
        "time_of_day": s.time_of_day.values, "upload_year": s.upload_year.values,
        "step_frequency_hz": t.cad_v1.values, "quality": t.q_v1.values, "valid": (valid & kept).values,
        "rider": (~kept).values, "box_rule_crosser": (t.rule_d == 1).values})
    table.to_csv(args.table, index=False, float_format="%.6g")
    # counts only (no value of step frequency by place or size before the protocol's time stamp)
    print(f"segments {len(seg)}, missing results {missing}, person tracks {len(table)}, "
          f"valid {int(table.valid.sum())} ({table.valid.mean():.1%}), valid box-rule crossers "
          f"{int((table.valid & table.box_rule_crosser).sum())}, localities with a valid track "
          f"{table[table.valid].locality_id.nunique()}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("main-segments")
    a.add_argument("--checkpoints", required=True)
    a.add_argument("--mapping", required=True)
    a.add_argument("--tracks", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("new-segments")
    b.add_argument("--selection", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("run")
    c.add_argument("--segments", required=True)
    c.add_argument("--boxes", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--rate", choices=["name", "production"], default="name")
    c.add_argument("--manifest")
    c.add_argument("--localities")
    c.add_argument("--workers", type=int, default=8)
    d = sub.add_parser("merge")
    d.add_argument("--segments", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--table", required=True)
    args = ap.parse_args()
    {"main-segments": main_segments, "new-segments": new_segments, "run": run, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()

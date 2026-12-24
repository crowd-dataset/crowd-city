"""Companions of the footpath walkers, and persons per minute of every segment, from the full run.

Companions: for every segment with valid footpath step frequencies (step_frequency/tracks_v2.csv.gz, not a crosser),
utils.crossing.companions.segment_companions on the segment's detections as the crossers' companions were found
(utils/city_size/this_run.py: read_segment with the run's duration limit, pieces of tracks joined), for the footpath
track ids. Writes OUTPUT/remade/crossings/footpath_companions.csv.gz (columns of crossings/companions.csv.gz).
Persons per minute: item 12 of the merged results (the crowding value of the main analysis), for every segment, with
the same segment key as picks.py. Writes OUTPUT/remade/crossings/segment_persons_per_min.csv.gz.

Usage: python footpath_companions.py CHECKPOINTS DETECTIONS [WORKERS]; CHECKPOINTS: folder of analysis.py's
batch_*.pickle; DETECTIONS: folder of <stem>.parquet (links resolved; a link into /mnt/globalwalk/crowd-city is read
under SPIKE_COPY when set)."""
import gzip
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import REPO, RUN, remade  # noqa: E402
from utils.crossing.companions import segment_companions  # noqa: E402
from utils.step_frequency.tracks import read_segment  # noqa: E402

COPY = os.environ.get("SPIKE_COPY")


def seconds_by_segment(folder):
    """segment -> duration limit of the run (key[2] of analysis.py's checkpoints)."""
    seconds = {}
    for path in sorted(Path(folder).glob("batch_*.pickle")):
        for stem, entry in pickle.loads(path.read_bytes()).items():
            seconds[stem] = (entry.get("key") or (stem, None, None))[2]
    return seconds


def resolve(path):
    path = Path(path)
    target = Path(os.readlink(path)) if path.is_symlink() else path
    if COPY and str(target).startswith("/mnt/globalwalk/crowd-city"):
        target = Path(COPY) / target.relative_to("/mnt/globalwalk/crowd-city")
    return target


def one(job):
    stem, path, seconds, tracks = job
    detections = read_segment(path, seconds, float(stem.rsplit("_", 1)[1]))
    return segment_companions(detections, path, stem, tracks)


def persons_per_min():
    with open(RUN / "merged" / "results.pickle", "rb") as file:
        r = pickle.load(file)
    stemkey = {}
    for item in (22, 12, 15, 23):
        for key, segs in (r[item] or {}).items():
            if isinstance(segs, dict):
                for stem in segs:
                    stemkey.setdefault(stem, key)
    rows = [(stem, (r[12].get(key) or {}).get(stem)) for stem, key in stemkey.items()]
    out = pd.DataFrame(rows, columns=["segment", "persons_per_min"]).dropna()
    out.to_csv(remade("crossings/segment_persons_per_min.csv.gz"), index=False, float_format="%.6g")
    print("segments with persons per minute", len(out), flush=True)


def main():
    checkpoints, detections = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    persons_per_min()
    tracks = pd.read_csv(REPO / "results/full_run/step_frequency/tracks_v2.csv.gz", dtype={"track": str})
    footpath = tracks[~tracks.crosser]
    seconds = seconds_by_segment(checkpoints)
    jobs, missing = [], 0
    for stem, g in footpath.groupby("stem"):
        path = detections / f"{stem}.parquet"
        if not (path.exists() or path.is_symlink()) or stem not in seconds:
            missing += 1
            continue
        jobs.append((stem, str(resolve(path)), seconds[stem], sorted(g.track)))
    print("segments", len(jobs), "missing", missing, flush=True)
    rows = []
    with Pool(workers) as pool:
        for i, part in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            rows.extend(part)
            if i % 2000 == 0:
                print("done", i, flush=True)
    out = pd.DataFrame(rows)[["segment", "track", "frames", "any_near_loose", "comp_primary", "comp_strict",
                              "comp_loose", "ids"]]
    with gzip.open(remade("crossings/footpath_companions.csv.gz"), "wt") as file:
        out.to_csv(file, index=False)
    print("tracks", len(out), "with frames", int((out.frames > 0).sum()), flush=True)


if __name__ == "__main__":
    main()

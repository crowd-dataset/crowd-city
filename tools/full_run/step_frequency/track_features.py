"""Step frequency and its spectral features for every track of the full run, vehicles included, from which the
definition was chosen (analysis.py itself calculates the pedestrians only). The calculation is in
utils/step_frequency/.

Tracks: every person, bicycle and motorcycle track of at least 3 s, every crosser, and a random sample of up to 20
car, bus and truck tracks per segment as tracks without a gait.
Writes RUN/step_frequency/track_features/tracks/<stem>.json (finished segments are skipped on a restart),
all_tracks_v2features.parquet, and the tables of each definition: segment_stats_{v1,v2,strict}.csv.gz,
tracks_{v2,strict}.csv.gz, tables_summary.json. Environment: WORKERS (default 7)."""
import json
import os
import pickle
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN, remade  # noqa: E402
from utils.step_frequency import definitions  # noqa: E402
from utils.step_frequency.tracks import CLASSES, COLUMNS, read_segment, segment_tracks  # noqa: E402

OUT = RUN / "step_frequency/track_features"


def load_checkpoints():
    """segment -> (locality id, seconds, ids of the box rule, ids of the road rule), from analysis.py's checkpoints."""
    segments = {}
    for path in sorted((RUN / "checkpoints").glob("batch_*.pickle")):
        for stem, entry in pickle.loads(path.read_bytes()).items():
            result = entry.get("result") or {}
            key = entry.get("key") or (stem, None, None)
            segments[stem] = (result.get("video_locality_id", key[1]), key[2], result.get("ids") or [],
                              entry.get("selected") or [])
    return segments


def rate_of(stem):
    """Exact frame rate of the video (from the surface labels), else the whole number in the segment's name."""
    path = RUN / "surface_labels/manifest" / f"{stem}.json"
    rate = float(json.loads(path.read_text()).get("video_fps") or 0) if path.exists() else 0
    return (rate, "manifest") if rate > 0 else (float(stem.rsplit("_", 1)[1]), "stem")


def one(job):
    stem, (locality, seconds, crossed, selected) = job
    path = OUT / "tracks" / f"{stem}.json"
    if path.exists():
        return True
    try:
        rate, source = rate_of(stem)
        detections = read_segment(RUN / "detections" / f"{stem}.parquet", seconds, float(stem.rsplit("_", 1)[1]))
        rows = segment_tracks(detections, stem, rate, crossed, selected, classes=tuple(CLASSES))
        part = path.with_suffix(".part")
        part.write_text(json.dumps({"stem": stem, "loc": locality, "rate": rate, "rate_source": source,
                                    "tracks": rows}, default=lambda v: v.item()))
        part.replace(path)
        return True
    except Exception:  # noqa: BLE001
        print(stem, traceback.format_exc(), flush=True)
        return False


def main():
    (OUT / "tracks").mkdir(parents=True, exist_ok=True)
    known = load_checkpoints()
    left_out = set(json.loads((RUN / "left_out_stems.json").read_text()))
    stems = sorted({p.stem for p in (RUN / "detections").glob("*.parquet")} - left_out)
    with Pool(int(os.environ.get("WORKERS", "7"))) as pool:
        done = list(pool.imap_unordered(one, [(s, known.get(s, (None, None, [], []))) for s in stems], chunksize=4))
    if not all(done):
        sys.exit(f"{done.count(False)} of {len(stems)} segments failed; run again")
    frames = []
    for path in sorted((OUT / "tracks").glob("*.json")):
        r = json.loads(path.read_text())
        if r["tracks"]:
            frames.append(pd.DataFrame(r["tracks"], columns=COLUMNS).assign(
                **{k: r[k] for k in ("stem", "loc", "rate", "rate_source")}))
    tracks = pd.concat(frames, ignore_index=True)
    tracks.to_parquet(OUT / "all_tracks_v2features.parquet", index=False)
    people, summary = tracks[tracks.cls == "person"], {}
    for name in definitions.DEFINITIONS:
        valid, kept = definitions.validity(people, name)
        crosser = definitions.is_crosser(people)
        summary[name] = {"tracks_in_population": int(kept.sum()), "valid": int((valid & kept).sum()),
                         "valid_crossers": int((valid & kept & crosser).sum()),
                         "valid_footpath": int((valid & kept & ~crosser).sum())}
        definitions.segment_sums(people, name).to_csv(remade(f"step_frequency/segment_stats_{name}.csv.gz"),
                                                      index=False, float_format="%.6g")
        if name != "v1":
            definitions.track_table(people, name).to_csv(remade(f"step_frequency/tracks_{name}.csv.gz"), index=False,
                                                         float_format="%.6g")
    remade("step_frequency/tables_summary.json").write_text(json.dumps(summary, indent=1))
    print("tracks", len(tracks), json.dumps(summary))


if __name__ == "__main__":
    main()

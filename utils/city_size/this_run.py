"""Crossing speed, step frequency and companions from the detections that this run of analysis.py analysed.

record() keeps what the run knows about its segments (_output/city_size/this_run/run.json), so that a later run with
cached results can use it too. build() calculates the step frequency of every pedestrian and the companions of every
crosser, takes the crossing speeds of the run, and writes the tables of results/full_run/ for this run. Each segment
is kept in a file of its own, so a stopped run continues where it was.

Slopes across localities need all localities. Therefore the run's tables replace the stored ones only if the run holds
every analysed locality of the stored results; otherwise build() lists the run's localities beside the stored results
(localities.csv, and the log), and the slopes come from the stored tables.
"""
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from utils.city_size.measures import DRIVE_LIMIT_HOURS, drive_hours, split_list
from utils.city_size.sources import OUTPUT
from utils.city_size.values import text_table
from utils.core import frame_rates
from utils.crossing.companions import segment_companions
from utils.step_frequency import definitions
from utils.step_frequency.tracks import COLUMNS, PERSON, read_segment, segment_tracks

FOLDER = OUTPUT / "this_run"
PLACE = ["locality", "state", "iso3"]
TRACKS = ["segment", "video", "track", "locality_id", "iso3", "channel", "duration_s", "median_height", "fps",
          "persons_per_min", "speed", "drive_hours"]


def record(tasks, places, box_rule, road_rule, counted, folder=FOLDER):
    """Keep the run's segments. tasks: the analysed detection files; places: locality id -> (locality, state, iso3);
    box_rule, road_rule: segment -> ids of the pedestrians whom each rule counts as crossing; counted: the ids that the
    run uses."""
    segments = {}
    for task in tasks:
        stem = str(task["filename_no_ext"])
        segments[stem] = {"file": str(task["file_path"]), "seconds": float(task["time_video"] or 0),
                          "place": [str(p or "") for p in places[int(task["video_locality_id"])]],
                          "box_rule": sorted(map(str, box_rule.get(stem, []))),
                          "road_rule": sorted(map(str, road_rule.get(stem, []))),
                          "counted": sorted(map(str, counted.get(stem, [])))}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps(segments, indent=0))


def _segment(job):
    """Step frequency and companions of one segment; from its file if that was made from the same input."""
    stem, info, path = job
    path = Path(path)
    rate = frame_rates.recorded_fps(stem)
    name_rate = float(stem.rsplit("_", 1)[1])
    key = [info["seconds"], info["box_rule"], info["road_rule"], info["counted"], rate, os.path.getsize(info["file"])]
    if path.exists():
        kept = json.loads(path.read_text())
        if kept["key"] == key:
            return kept
    detections = read_segment(info["file"], info["seconds"], name_rate)
    result = {"key": key, "stem": stem, "rate_source": "manifest" if rate else "stem",
              "tracks": segment_tracks(detections, stem, rate or name_rate, info["box_rule"], info["road_rule"],
                                       classes=(PERSON,)),
              "companions": segment_companions(detections, info["file"], stem, info["counted"])}
    part = path.with_suffix(".part")
    part.write_text(json.dumps(result, default=lambda v: v.item()))
    part.replace(path)
    return json.loads(path.read_text())


def _segments(run, folder, log):
    """Results of all segments, calculated in parallel."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(stem, info, str(folder / f"{stem}.json")) for stem, info in run.items() if os.path.exists(info["file"])]
    if len(jobs) < len(run):
        log(f"This run: {len(run) - len(jobs)} detection files are no longer there and are left out.")
    workers = int(os.environ.get("CROWD_CSV_WORKERS") or 0) or min(8, max(1, (os.cpu_count() or 2) - 1))
    if workers == 1 or len(jobs) < 4:
        yield from map(_segment, jobs)
        return
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(_segment, jobs, chunksize=4)


def _crossings(speeds, run, ids, stored, persons_per_min):
    """Tables of the crossings, and of those with a reliable speed."""
    speeds = speeds.rename(columns={"source_id": "segment", "prediction_track_id": "track"})
    speeds = speeds[speeds.segment.isin(run)].copy()
    speeds["valid"] = (speeds.speed_status == "valid").astype(int)
    speeds["speed_P"] = pd.to_numeric(speeds.estimated_crossing_speed_mps, errors="coerce").where(speeds.valid == 1)
    speeds["fps_name"] = speeds.segment.str.rsplit("_", n=1).str[1].astype(float)
    picks = speeds[["segment", "track", "valid", "speed_P", "fps_name"]]
    mapping = stored.csv("localities/mapping.csv.gz")
    channel = {}
    for r in mapping.itertuples():
        for video, name in zip(split_list(r.videos), split_list(r.channel)):
            channel.setdefault(video, name)
    hours = drive_hours(mapping)
    kept = speeds[speeds.valid == 1].copy()
    kept["video"] = kept.segment.str.rsplit("_", n=2).str[0]
    kept["locality_id"] = kept.segment.map(ids)
    kept["iso3"] = kept.segment.map({stem: info["place"][2] for stem, info in run.items()})
    kept["channel"] = kept.video.map(channel).fillna(kept.video)
    kept["drive_hours"] = kept.video.map(hours)
    kept["persons_per_min"] = kept.segment.map(persons_per_min)
    kept["speed"] = kept.speed_P
    kept = kept.rename(columns={"duration_seconds": "duration_s"})
    return picks, kept[kept.locality_id.notna()][TRACKS]


def build(stored, speeds_file, persons_per_min=None, folder=FOLDER, log=print):
    """Make and compare this run's tables. Returns the folder of the tables if the run holds every analysed locality of
    the stored results, else None. stored: the Tables of the stored results."""
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    log(f"This run: step frequency and companions of the pedestrians in {len(run)} segments.")
    mapping = stored.csv("localities/mapping.csv.gz", keep_default_na=False, usecols=["id", *PLACE])
    id_of = {(r.locality, r.state, r.iso3): int(r.id) for r in mapping.itertuples()}
    # localities are matched by name, state and country: their numbers differ between versions of the mapping
    ids = {stem: id_of.get(tuple("" if p == "NA" else p for p in info["place"])) or id_of.get(tuple(info["place"]))
           for stem, info in run.items()}

    tracks, together = [], []
    for result in _segments(run, folder / "segments", log):
        frame = pd.DataFrame(result["tracks"], columns=COLUMNS)
        frame.insert(0, "stem", result["stem"])
        frame["rate_source"] = result["rate_source"]
        tracks.append(frame)
        together += result["companions"]
    tracks = pd.concat([t for t in tracks if len(t)], ignore_index=True)
    numbers = [c for c in COLUMNS if c not in ("track", "cls")]
    tracks[numbers] = tracks[numbers].astype(float)
    tracks["loc"] = tracks.stem.map(ids)
    speeds = pd.read_csv(speeds_file, dtype={"prediction_track_id": str, "source_id": str})
    picks, reliable = _crossings(speeds, run, ids, stored, persons_per_min or {})
    tables = {"crossings/picks.csv.gz": picks, "crossings/reliable_crossings.csv.gz": reliable,
              "crossings/companions.csv.gz": pd.DataFrame(together),
              "step_frequency/tracks_v2.csv.gz": definitions.track_table(tracks, "v2")}
    for d in ("v1", "v2"):
        tables[f"step_frequency/segment_stats_{d}.csv.gz"] = definitions.segment_sums(tracks, d)
    out = folder / "tables"
    for name, table in tables.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / name, index=False)
    _same_segments(tables, stored, set(run), log)
    _localities(tables, stored, run, ids, folder, log)

    needed = set(stored.csv("step_frequency/segment_stats_v1.csv.gz", usecols=["loc"])["loc"].dropna().astype(int))
    missing = needed - {i for i in ids.values() if i}
    if missing:
        log(f"This run holds {len(needed) - len(missing)} of the {len(needed)} analysed localities; the slopes across "
            "localities are calculated from the stored results of the full run.")
        return None
    log(f"This run holds all {len(needed)} analysed localities: the analysis uses its crossings, step frequencies and "
        "companions.")
    return out


def _same_segments(tables, stored, run, log):
    """Compare single pedestrians with the stored results, for the segments that both hold."""
    for label, name, segment, columns in (
            ("crossing speed (m/s)", "crossings/picks.csv.gz", "segment", ["speed_P"]),
            ("step frequency (Hz)", "step_frequency/tracks_v2.csv.gz", "stem", ["cad_hz"]),
            ("companion", "crossings/companions.csv.gz", "segment", ["comp_primary", "comp_strict", "comp_loose"])):
        before = stored.csv(name, dtype={"track": str, segment: str})
        before["track"] = before.track.str.replace(r"\.0$", "", regex=True)
        before = before[before[segment].isin(run)].dropna(subset=columns)
        now = tables[name].dropna(subset=columns)
        now = now[now[segment].isin(before[segment])]
        both = before.merge(now, on=[segment, "track"], suffixes=("_stored", ""))
        if not len(both):
            log(f"This run against the stored results, {label}: no pedestrian in both.")
            continue
        difference = max(float((both[c].astype(float) - both[f"{c}_stored"].astype(float)).abs().max())
                         for c in columns)
        log(f"This run against the stored results, {label}: {both[segment].nunique()} segments, {len(both)} "
            f"pedestrians in both, {len(before) - len(both)} only stored, {len(now) - len(both)} only in this run; "
            f"largest difference {difference:.2g}.")


def _localities(tables, stored, run, ids, folder, log):
    """Means per locality of this run beside those of the stored results."""
    place = {ids[stem]: ", ".join(p for p in info["place"] if p) for stem, info in run.items() if ids[stem]}
    unknown = sorted({", ".join(info["place"]) for stem, info in run.items() if not ids[stem]})
    if unknown:
        log(f"Localities of this run that the stored results do not hold: {'; '.join(unknown)}.")
    out = pd.DataFrame({"locality": place})
    hours = drive_hours(stored.csv("localities/mapping.csv.gz"))

    def means(table, loc, value):
        g = table[table[loc].isin(place)].groupby(table[loc])[value]
        return g.mean(), g.size()

    for label, read in (("this_run", lambda n: tables[n]), ("stored", lambda n: stored.csv(n, low_memory=False))):
        speed = read("crossings/reliable_crossings.csv.gz")
        speed = speed[~(speed.drive_hours > DRIVE_LIMIT_HOURS)]
        step = read("step_frequency/tracks_v2.csv.gz")
        step = step[~(step.stem.str.rsplit("_", n=2).str[0].map(hours) > DRIVE_LIMIT_HOURS)]
        crosser = step.crosser.astype(bool)
        for name, (mean, count) in (("speed_mps", means(speed, "locality_id", "speed")),
                                    ("step_frequency_crossers_hz", means(step[crosser], "loc", "cad_hz")),
                                    ("step_frequency_footpath_hz", means(step[~crosser], "loc", "cad_hz"))):
            out[f"{name}_{label}"], out[f"{name}_{label}_n"] = mean, count
    counts = [c for c in out if c.endswith("_n")]
    out[counts] = out[counts].fillna(0).astype(int)
    out = out[["locality", *sorted(out.columns[1:], key=lambda c: (c.split("_this")[0].split("_stored")[0],
                                                                   "stored" in c, c))]]
    out.to_csv(folder / "localities.csv", index_label="id")
    heads = ("speed (m/s)", "steps, crossers (Hz)", "steps, footpath (Hz)")
    rows = [["Locality", *(f"{head}, {label}" for head in heads for label in ("this run", "stored"))]]
    for r in out.to_dict("records"):
        cells = [r["locality"]]
        for name in ("speed_mps", "step_frequency_crossers_hz", "step_frequency_footpath_hz"):
            for label in ("this_run", "stored"):
                n = r[f"{name}_{label}_n"]
                cells.append(f"{r[f'{name}_{label}']:.3f} ({n})" if n else "- (0)")
        rows.append(cells)
    log("Means per locality, this run beside the stored full run (in brackets: pedestrians):\n" + text_table(rows))

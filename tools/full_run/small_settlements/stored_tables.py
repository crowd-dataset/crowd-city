"""The tables of the small-settlement extension in the form that tools/store_full_run.py stores and analysis.py reads.

Writes into OUT/small_settlements/ (OUT is a source folder for `python -m tools.store_full_run OUT --only
small_settlements/`):
  segments.csv.gz       first stage: one row per segment (new localities and main sample) with its locality, sample,
                        channel, time of day, upload year, pedestrians per minute and the counts of person tracks and
                        riders (for the share of valid readings)
  valid_tracks.csv.gz   first stage: one row per valid step-frequency reading (segment, box-rule crosser flag, median
                        box height, step frequency at the whole-number rate)
  crossings.csv.gz      second stage: crossings with a valid speed in the new localities below 50,000 (segment, track,
                        exact frame rate, production speed, speed of the absolute model)
  tracks_v2.csv.gz      second stage: valid step-frequency readings at the exact rate (columns of
                        step_frequency/tracks_v2.csv.gz; crosser = box rule or road rule)
  rule_counts.csv.gz    second stage: box-rule crossers, road-rule picks and both, per segment
  checks.json           results of the checks made before the outcomes (comparability, same detection files,
                        reproduction on main-sample segments, same box-rule crossers)

Usage: python stored_tables.py WORK OUT
WORK: the working folder of the extension (box_pass merge output tracks_box_only.csv.gz, comparability.json,
check4/check4_same_files.json, and stage2/ with picks_stage2.csv.gz, tracks_v2_stage2.csv.gz,
segment_rule_counts.csv.gz, reproduction.json, check2.json); the components of the absolute speed model are read from
ABSOLUTE_MODEL (environment, the absolute_model.json of tools/full_run/speed_model/fit_absolute_model.py)."""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import speed_estimation_harness as H  # noqa: E402


def main(work, out):
    work, out = Path(work), Path(out) / "small_settlements"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(work / "tracks_box_only.csv.gz", dtype={"segment": str, "video": str, "channel": str})
    g = t.groupby("segment", sort=True)
    seg = g.agg(sample=("sample", "first"), locality_id=("locality_id", "first"), channel=("channel", "first"),
                time_of_day=("time_of_day", "first"), upload_year=("upload_year", "first"),
                pedestrians_per_min=("pedestrians_per_min", "first"), person_tracks=("track", "size"),
                riders=("rider", "sum")).reset_index()
    seg.to_csv(out / "segments.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    v = t[t.valid.astype(bool)]
    v = pd.DataFrame({"segment": v.segment, "crosser": v.box_rule_crosser.astype(bool).astype(int),
                      "median_box_height": v.median_box_height, "step_frequency_hz": v.step_frequency_hz})
    v.to_csv(out / "valid_tracks.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    s2 = work / "stage2"
    p = pd.read_csv(s2 / "picks_stage2.csv.gz", dtype={"prediction_track_id": str})
    p = p[p.speed_status == "valid"]
    comp = json.loads(Path(os.environ["ABSOLUTE_MODEL"]).read_text())["components"]
    absolute = [H.component_prediction(types.SimpleNamespace(compensated_robust_speed_proxy_mps=x), comp)
                if np.isfinite(x) else np.nan for x in p.compensated_robust_speed_proxy_mps]
    pd.DataFrame({"segment": p.source_id, "track": p.prediction_track_id, "fps": p.fps,
                  "speed": p.estimated_crossing_speed_mps, "speed_absolute": np.round(absolute, 7)}).to_csv(
        out / "crossings.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    tv = pd.read_csv(s2 / "tracks_v2_stage2.csv.gz", dtype=str)
    tv[["stem", "loc", "track", "rule_d", "selected", "dur_s", "med_h", "cad_hz", "crosser"]].to_csv(
        out / "tracks_v2.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    rc = pd.read_csv(s2 / "segment_rule_counts.csv.gz").sort_values("stem")
    rc.rename(columns={"stem": "segment"}).to_csv(out / "rule_counts.csv.gz", index=False,
                                                  compression={"method": "gzip", "mtime": 0})

    def read(name):
        return json.loads((work / name).read_text())

    same = read("check4/check4_same_files.json")
    checks = {"comparability": read("comparability.json"),
              "same_detection_files": {k: same[k] for k in ("segments", "on_server", "identical",
                                                            "in_move_records")},
              "reproduction": read("stage2/reproduction.json"),
              "same_box_rule_crossers": read("stage2/check2.json")}
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    for f in sorted(out.iterdir()):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])

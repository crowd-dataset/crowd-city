"""Write results/full_run/, the stored results that analysis.py reads when a quantity cannot be computed in its
own run.

Usage: python -m tools.store_full_run SOURCE [TARGET] [--only PREFIX]
SOURCE holds the tables of a full run under the same names (the tables of analysis.py's run folder and of
tools/full_run/). Only the columns that the analysis reads are kept, as they are written in the source (no number is
changed). The detailed lidar tables (one row per pedestrian with recording identifiers) stay out: the datasets'
licences do not allow sharing them, so tools/full_run/lidar/summary.py writes their aggregates.
--only PREFIX stores only the tables whose names start with PREFIX (for example small_settlements/, written by
tools/full_run/small_settlements/stored_tables.py) and leaves every other stored table as it is.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from utils.city_size.sources import ROOT, STORED

TRACKS = ["segment", "video", "track", "locality_id", "iso3", "channel", "duration_s", "median_height", "fps",
          "persons_per_min", "speed", "drive_hours"]
CSV = {
    "localities/mapping.csv.gz": ["id", "locality", "state", "country", "iso3", "continent", "lat", "lon",
                                  "population_locality", "avg_height", "videos", "time_of_day", "start_time",
                                  "end_time", "upload_date", "channel"],
    "localities/ghsl_match.csv.gz": ["id", "match", "ucdb_id", "ucdb_name", "ucdb_area_km2", "ucdb_pop",
                                     "distance_km"],
    "localities/gdp_per_head.csv.gz": ["id", "gdp_pc_ppp2021", "gdp_ppp_source"],
    "economy/world_bank_gdp_per_head_2005_2024.csv.gz": None, "economy/world_bank_income_groups.csv": None,
    "footage/segment_frames.csv.gz": ["stem", "rows", "f_min", "f_max", "fps"],
    "footage/selection_draw.csv.gz": None,
    "footage/frame_rates.csv.gz": ["store", "stem", "stem_rate", "detection_fps", "source_fps", "video_fps",
                                   "video_fps_values"],
    "crossings/reliable_crossings.csv.gz": TRACKS,
    "crossings/reliable_crossings_name_rate.csv.gz": TRACKS,
    "crossings/picks.csv.gz": ["segment", "track", "valid", "speed_P", "fps_name"],
    "crossings/picks_name_rate.csv.gz": ["segment", "track", "valid", "speed_P"],
    "crossings/exact_rate_replay.csv.gz": ["segment", "kind", "track", "status"],
    "crossings/crossings_on_road.csv.gz": ["segment", "track", "speed"],
    "crossings/companions.csv.gz": ["segment", "track", "frames", "any_near_loose", "comp_primary", "comp_strict",
                                    "comp_loose", "ids"],
    "crossings/footpath_companions.csv.gz": ["segment", "track", "frames", "any_near_loose", "comp_primary",
                                             "comp_strict", "comp_loose", "ids"],
    "crossings/segment_persons_per_min.csv.gz": ["segment", "persons_per_min"],
    "crossings/speed_by_locality.csv": ["locality", "state", "country", "source_videos", "person_tracks",
                                        "detected_crossing_tracks", "analysed_crossing_tracks",
                                        "reliable_metric_speed_tracks", "median_crossing_speed_mps"],
    "step_frequency/tracks_v2.csv.gz": ["stem", "loc", "track", "rule_d", "selected", "dur_s", "med_h", "cad_hz",
                                        "crosser"],
    "step_frequency/segment_stats_v1.csv.gz": ["stem", "measure", "n_valid", "n_all", "loc", "rate_source"],
    "step_frequency/segment_stats_v2.csv.gz": ["stem", "measure", "n_valid", "n_all", "loc"],
    "step_frequency/candidates.csv": None, "step_frequency/locality_means_v2.csv": None,
    "step_frequency/agreement_with_speed.csv": None, "wealth/wealth_rows.csv": None,
    "wealth/wealth_city_size.csv": None, "lidar/dashcam_response_by_class.csv": None, "field/bornstein_1976.csv": None,
    **{f"step_frequency/table_{d}.csv": None for d in ("v1", "v2", "strict")},
    **{f"city_size/{t}_{m}.csv": None for t in ("rows", "controls")
       for m in ("P_speed", "sf_v2_crossers", "sf_v2_footpath")},
    **{f"city_size/rows_{m}.csv": None for m in ("sf_v1_crossers", "sf_strict_crossers", "sf_strict_footpath")},
    **{f"small_settlements/{t}.csv.gz": None
       for t in ("segments", "valid_tracks", "crossings", "tracks_v2", "rule_counts")},
}
JSON = {
    "footage/analysed_localities.json": None, "footage/selection_draw.json": None,
    "footage/localities_without_segments.json": None,
    "step_frequency/first_pass_summary.json": None, "step_frequency/tables_summary.json": None,
    "step_frequency/octave_count.json": None, "step_frequency/null_thresholds.json": None,
    "step_frequency/analysis_v2.json": ["reliability_and_checks", "agreement", "counts"],
    "field/wiseman_P_speed.json": ["n_field", "P_speed"],
    **{f"field/wiseman_{m}.json": None for m in ("sf_v2_crossers", "sf_v2_footpath")},
    **{f"field/levine_{m}.json": None for m in ("P_speed", "sf_v2_crossers", "sf_v2_footpath")},
    **{f"city_size/results_{m}.json": ["measure", "unit", "classes", "all_covariates", "quadratic",
                                       "after_plan_crowding"]
       for m in ("P_speed", "sf_v2_crossers", "sf_v2_footpath")},
    **{f"lidar/{n}.json": None for n in ("waymo_calibration", "av2_tests", "lidar_response", "conversion_constants",
                                         "comparison", "av2_completeness", "waymo_companion")},
    "small_settlements/checks.json": None,
}


def _source(folder, name):
    for candidate in (folder / name, folder / name.removesuffix(".gz")):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(folder / name)


def speed_model_settings(folder):
    """The settings of the speed model, its training and its gates that the analysis reports (not the model)."""
    model = json.loads((folder / "lidar/waymo/production_model.json").read_text())
    report = json.loads((folder / "lidar/waymo/crossing_calibration_report.json").read_text())
    tracking = json.loads((folder / "lidar/waymo/tracking_settings.json").read_text())
    keep = ("feature_names", "extra_trees_n_estimators", "variance_expansion_factor", "variance_correction_cap_mps",
            "development_tracks", "development_sources", "reliability_gates")
    return {**{k: model[k] for k in keep},
            "test_tracks": model["external_test_metrics"]["all_model_eligible_metrics"]["count"],
            "training_sequences": report["training_sequences"],
            "crossing_parameters": {k: report["crossing_parameters"][k]
                                    for k in ("boundary_left", "boundary_right", "min_crossing_x_range")},
            "detector_image_size": tracking["tracking"]["yolo_imgsz"]}


def main(source, target=STORED, only=None):
    source, target = Path(source), Path(target)
    for name, columns in CSV.items():
        if only and not name.startswith(only):
            continue
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pd.read_csv(_source(source, name), dtype=str, keep_default_na=False,
                            comment="#" if name.startswith("field/") else None)
        if columns:
            table = table[columns]
        table.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)
    for name, keys in JSON.items():
        if only and not name.startswith(only):
            continue
        value = json.loads((source / name).read_text())
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: value[k] for k in keys} if keys else value, indent=1))
    if only:
        print(f"stored only the tables under {only}")
        return
    (target / "lidar" / "speed_model_settings.json").write_text(json.dumps(speed_model_settings(source), indent=1))
    left_out = [line.split()[-1] for line in (source / "footage/segments_left_out.txt").read_text().splitlines()
                if line.strip()]
    (target / "footage" / "segments_left_out.txt").write_text("\n".join(left_out) + "\n")
    listed = source / "footage/segments_analysed.csv.gz"
    if listed.exists():
        shutil.copy(listed, target / "footage" / listed.name)
    total = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"{target.relative_to(ROOT) if target.is_relative_to(ROOT) else target}: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    arguments = sys.argv[1:]
    prefix = None
    if "--only" in arguments:
        i = arguments.index("--only")
        prefix = arguments[i + 1]
        del arguments[i:i + 2]
    if len(arguments) not in (1, 2):
        raise SystemExit(__doc__)
    main(*arguments, only=prefix)

# Programs behind the stored results

`analysis.py` calculates crossings, speeds, step frequency and companions, and every table, value and figure. These programs made the remaining tables of [`results/full_run/`](../../results/full_run/README.md): they join the parts of the full run, choose the definition of step frequency, test the measures against lidar, and collect population, income and field studies. They need not be run.

Each program reads tables from one folder (`CROWD_FULL_RUN_INPUTS`, default `_output/full_run/inputs/`) and writes to another (`CROWD_FULL_RUN_OUTPUT`, default `_output/full_run/output/`), under the name of the input table, so that the two can be compared; an input is never overwritten. Those marked R also need the detection files and the output of the pipeline for all segments, in the folder `CROWD_FULL_RUN`; `paths.py` describes its layout. Run a program from the root of the repository, for example `uv run python tools/full_run/city_size/wealth_checks.py`. Afterwards `uv run python -m tools.store_full_run FOLDER` writes the stored results.

| Folder | Programs, in order |
|---|---|
| `crossings/` | R `merge_parts.py` (with `merge_tables.py`) joins the parts of the full run; R `picks.py` and R `crossings_on_road.py` the crossings; R `footpath_companions.py` companions of the footpath pedestrians and persons per minute of every segment; R `frame_rates.py` and R `segment_frames.py` exact frame rates and frame ranges; R `exact_rate_replay.py` speeds at the exact rate; `exact_rate_picks.py`, `reliable_crossings.py` the crossings with a reliable speed; `selection_draw.py` the draw of footage; R `localities_without_segments.py` |
| `step_frequency/` | `first_definition.py` the first definition and its test; R `track_features.py` step frequency and spectral features of all tracks, vehicles included, and the tables per definition; `null_thresholds.py`, `candidates_synthetic_lidar.py`, R `candidates_footage.py`, `candidates_merge.py` choice of the definition; R `octave_count.py`; `locality_analysis.py v1\|v2\|strict` locality means; `agreement_with_speed.py` |
| `city_size/` | `city_size_analysis.py --measure M` for each measure; `wealth_checks.py`; R `planted_effect.py speeds` and `planted_effect.py analyse` the planted-effect check (after `city_size_analysis.py`) |
| `population_income/` | R `urban_centres.py` population of the urban centre; `gdp_world_bank.py`, `gdp_imf_fill.py` GDP per head; `income_groups.py`; `fua_match.py` functional urban area of each locality (GHS-FUA, needs geopandas); `locality_temperature.py` air temperature of each locality (NASA POWER) |
| `field_speeds/` | `wiseman_speed.py`, `locality_means.py`, `wiseman_step_frequency.py`, `levine.py`: walking speeds measured in the field |
| `lidar/` | `waymo_calibration.py` response of the speed model on Waymo; R `av2_list.py`, R `av2_chain.py`, R `av2_completeness.py`, R `av2_step_frequency.py` the same pipeline on Argoverse 2; R `footpath_walkers.py` pedestrians walking along the street against lidar speed; `av2_tests.py`, `comparison.py`; `perturb_waymo.py`, R `perturb_av2.py`, `dashcam_sample.py`, R `perturb_dashcam.py` (all with `perturbation.py`) response to a changed sideways motion; `lidar_response.py`, `dashcam_response.py`, `conversion_constants.py`; `waymo_companion.py`; `summary.py` the aggregates that the repository stores |
| `speed_model/` | `fit_absolute_model.py` a speed model without inputs relative to the segment's other pedestrians (the qualified candidate of the Waymo calibration with the lowest cross-validated error among those without such inputs), fitted and checked against the stored cross-validation; R `absolute_model_features.py` the model inputs of every crossing with a reliable speed; `absolute_model_crossings.py` its crossing speeds; `absolute_model_conversion.py` its lidar accuracy and conversion constant (after the `lidar/` programs) |

Programs that read video frames or their times use the timing helper of the CROWD repository through `utils/core/box_frames.py`; set `CROWD_REPO` to a checkout of it.

## Input files

"Stored" = the columns that the analysis reads are in `results/full_run/`. "On request" = available from the authors. "Provider" = fetch from the provider; the licence of the provider applies. `_name_rate` marks speeds at the whole-number frame rate in the file name instead of the exact one.

| File | Content and main columns | Source | Where |
|---|---|---|---|
| `localities/mapping.csv` | the localities and their footage at the time of the analysis: `id`, `locality`, `country`, `iso3`, `lat`, `lon`, `population_locality`, `videos`, `start_time`, `end_time`, `channel` | CROWD, [version of 28 October 2026](https://github.com/crowd-dataset/crowd/blob/b599b9679e6fcff2bef666e56c102c6210dfc0db/mapping.csv) | Provider |
| `localities/ghsl_match.csv` | urban centre of each locality: `match`, `ucdb_name`, `ucdb_pop`, `ucdb_area_km2`, `distance_km` | GHS-UCDB R2024A, European Commission, JRC, <https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd>; reuse with acknowledgement | Stored; the rest on request |
| `localities/gdp_per_head.csv`, `gdp_per_head_world_bank.csv` | GDP per head in the year of the footage: `gdp_pc_usd`, `gdp_pc_ppp2021`, `gdp_ppp_source` | World Bank (CC BY 4.0); IMF where the World Bank has no value | Stored; the rest on request |
| `economy/NY.GDP.PCAP.*.json`, `world_bank_*.csv` | World Development Indicators as downloaded; income groups 2025 | World Bank, CC BY 4.0 | Provider |
| `economy/imf_*` | World Economic Outlook, PPP GDP per head, and the filled values | IMF, its terms of use | Provider |
| `crossings/picks*.csv.gz` | every crossing the road rule counted: `segment`, `track`, `city_key`, `valid`, `speed_P` (whole track), `speed_22` (on the road), `persons_per_min` | CROWD | Stored; the rest on request |
| `crossings/reliable_crossings*.csv.gz` | those with a reliable speed: `segment`, `track`, `locality_id`, `channel`, `speed`, `median_height`, `drive_hours` | CROWD | Stored; the rest on request |
| `crossings/crossings_on_road.csv.gz`, `exact_rate_replay.csv.gz`, `speed_by_locality.csv` | speed on the road; speeds at both frame rates; counts per locality | CROWD | Stored; the rest on request |
| `crossings/companions*.csv*` | `comp_primary`, `comp_strict`, `comp_loose`: walks with a companion under three rules | CROWD | Stored; the rest on request |
| `footage/*` | draw of footage, frame rates, frame ranges, segments left out, videos with a doubtful frame rate or playback speed, analysed localities | CROWD | Stored; the rest on request |
| `step_frequency/segment_stats_*.csv.gz`, `tracks_*.csv.gz` | step frequency per segment (`n_valid`, sums `c`, `c2`) and per track (`cad_hz`, `q`, `dur_s`, `med_h`, `crosser`) for the first (v1), chosen (v2) and strict definition | CROWD | Stored; the rest on request |
| `step_frequency/` other files | locality means, tables and results per definition; candidate definitions and their criteria; synthetic tracks; early box speeds | CROWD | Stored; the rest on request |
| `step_frequency/waymo_tracks.csv` | step frequency (`cad`, `q`) and lidar speed (`ref`) of 193 tracks | Waymo Open Dataset, non-commercial licence | Not shared (licence) |
| `city_size/*`, `wealth/*` | `rows_`, `localities_`, `composition_`, `controls_` and `results_` per measure; income rows | CROWD | Stored; the rest on request |
| `lidar/waymo/*`, `lidar/waymo_*`, `lidar/lidar_response*` | Waymo tracks: boxes, features, estimates and lidar speeds; the frozen speed model; results | Waymo Open Dataset, non-commercial licence, <https://waymo.com/open/terms> | Not shared (licence) |
| `lidar/av2/*`, `lidar/av2_*`, `lidar/comparison.json` | the same for Argoverse 2 | Argoverse 2 Sensor Dataset, CC BY-NC-SA 4.0 | Not shared (licence) |
| `lidar/dashcam_*`, `lidar/conversion_constants.json` | response of the speed model on 21,441 crossings; conversion constants | CROWD | Stored; the rest on request |
| `field/bornstein_1976.csv`, `wiseman_2006.csv`, `levine_1999.csv` | walking speeds measured in the field, typed from the sources named in each file | the publications and press reports | Bornstein stored; the others not shared |
| `field/` other files | matching of the field places to localities (made by hand before any comparison) and results | CROWD | Stored; the rest on request |

The MIT licence of the code does not cover the input files.

# Calculation of the paper's numbers and tables

The scripts behind every number and table of the paper. The figures have their own code and data
(`utils/plotting/paper_figures.py`, [`paper_data/`](../paper_data/README.md)).

## Run

Put the input files (table below) in `paper_analysis/inputs/`, then, from the root of the repository:

```command line
uv run python paper_analysis/run_all.py
```

It takes about two minutes on a laptop and needs no video, detection file or GPU. Two environment variables set other
folders: `CROWD_PAPER_INPUTS` (default `paper_analysis/inputs/`) and `CROWD_PAPER_OUTPUT` (default
`paper_analysis/output/`). Neither folder is part of the repository. `--from SCRIPT` starts at a later script.

| Order | Script in `build/` | Makes |
|---|---|---|
| 1 | `calibration.py` | `calibration.json`: the constants that convert differences in estimated speed to real ones, with their draws |
| 2 | `main_results.py` | `results_main.json`, `data/main_rows.csv`: city-size rows, controls, reliability, variance components |
| 3 | `numbers_main.py` | `numbers.csv`, `numbers.tex` (one LaTeX macro per number, with its source) and the main tables |
| 4 | `robustness_results.py` | `results_robustness.json`: classes, samples, thresholds, wealth, field comparison |
| 5 | `rate_results.py` | `results_rates.json`: comparison of exact and rounded frame rates, constants, selected step frequency |
| 6 to 8 | `numbers_robustness.py`, `numbers_methods.py`, `numbers_rates.py` | further numbers (added to `numbers.csv` and `.tex`) and the supplementary tables in `tables/` |
| 9 | `figure_data.py` | `paper_data/`: the data of the figures |
| 10 | `check_numbers.py` | `checks.csv`: checks of the numbers against the results they come from; stops if one fails |

Steps 2, 4 and 5 also recompute the stored results of the earlier stage (`upstream/`) and stop if one differs
(`reproduction.csv`). `shared.py` holds the common functions. `recorded.py` holds the few facts that no table contains,
such as the result of the manual review of crossings.

## The scripts that made the input tables

`upstream/` holds the scripts that made the input tables from the output of the pipeline (`analysis.py`), the lidar data
sets and the public statistics. They need not be run. A script writes to `output/remade/` under the name of the input
table, so that the two can be compared; it never overwrites an input. The scripts marked R need the detection files and
the output of the pipeline (about 52,000 segments), in the folder `CROWD_PAPER_RUN`; `paths.py` describes its layout.

| Folder | Scripts, in order |
|---|---|
| `crossings/` | R `merge_parts.py` (with `merge_tables.py`) joins the parts of the pipeline's run; R `picks.py` and R `crossings_on_road.py` the crossings; R `frame_rates.py` and R `segment_frames.py` exact frame rates and frame ranges; R `exact_rate_replay.py` speeds at the exact rate; `exact_rate_picks.py`, `reliable_crossings.py` the crossings with a reliable speed; `selection_draw.py` the draw of footage; R `localities_without_segments.py` |
| `step_frequency/` | `cadence_box.py` the method and its first definition; R `first_pass.py`, R `segment_stats_v1.py` first pass over all tracks; R `track_features.py` spectral features; `null_thresholds.py`, `candidates_synthetic_lidar.py`, R `candidates_footage.py`, `candidates_merge.py` choice of the definition; R `tables_by_definition.py`, R `octave_count.py` the chosen definition (v2) and a strict one; `locality_analysis.py v1\|v2\|strict` locality means; `agreement_with_speed.py` |
| `companions/` | R `companion.py`, then R `companion.py --added` and `companions_append.py`: who walks with a companion; `waymo_companion.py` the check on Waymo |
| `city_size/` | `city_size_analysis.py --measure M` for each measure; `wealth_checks.py` |
| `population_income/` | R `ghsl_fetch.py`, R `ghsl_match.py` population of the urban centre; `gdp_world_bank.py`, `gdp_imf_fill.py` GDP per head; `income_groups.py` |
| `field_speeds/` | `wiseman_speed.py`, `locality_means.py`, `wiseman_step_frequency.py`, `levine.py`: walking speeds measured in the field |
| `lidar/` | `waymo_calibration.py` response of the speed model on Waymo; R `av2_list.py`, R `av2_chain.py`, R `av2_completeness.py`, R `av2_step_frequency.py` the same pipeline on Argoverse 2; `av2_tests.py`, `comparison.py`; `perturb_waymo.py`, R `perturb_av2.py`, `dashcam_sample.py`, R `perturb_dashcam.py` (all with `perturbation.py`) response to a changed lateral motion; `lidar_response.py`, `dashcam_response.py`, `conversion_constants.py` |

Scripts that read video frames or their times use the timing helper of the CROWD repository through
`utils/core/box_frames.py`; set `CROWD_REPO` to a checkout of it.

## Input files

"On request" = available from the corresponding author. "Provider" = fetch from the provider; the
licence of the provider applies. A `segment` (or `stem`) is `<video id>_<start second>_<frame rate>`; `loc`, `locality_id`
and `id` are the `id` of `mapping.csv`; `_name_rate` marks speeds at the whole-number frame rate in the file name instead
of the exact one.

| File | Content and main columns | Source | Where |
|---|---|---|---|
| `localities/mapping.csv` | the localities and their footage at the time of the analysis: `id`, `locality`, `country`, `iso3`, `lat`, `lon`, `population_locality`, `videos`, `start_time`, `end_time`, `channel` | CROWD, [version of 28 October 2026](https://github.com/crowd-dataset/crowd/blob/b599b9679e6fcff2bef666e56c102c6210dfc0db/mapping.csv) | Provider |
| `localities/ghsl_match.csv` | urban centre of each locality: `match`, `ucdb_name`, `ucdb_pop`, `ucdb_area_km2`, `distance_km` | GHS-UCDB R2024A, European Commission, JRC, <https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd>; reuse with acknowledgement | On request |
| `localities/gdp_per_head.csv`, `gdp_per_head_world_bank.csv` | GDP per head in the year of the footage: `gdp_pc_usd`, `gdp_pc_ppp2021`, `gdp_ppp_source` | World Bank (CC BY 4.0); IMF where the World Bank has no value | On request |
| `economy/NY.GDP.PCAP.*.json`, `world_bank_*.csv` | World Development Indicators as downloaded; income groups 2025 | World Bank, CC BY 4.0 | Provider |
| `economy/imf_*` | World Economic Outlook, PPP GDP per head, and the filled values | IMF, its terms of use | Provider |
| `crossings/picks*.csv.gz` | every crossing the road rule counted: `segment`, `track`, `city_key`, `valid`, `speed_P` (whole track), `speed_22` (on the road), `persons_per_min` | CROWD | On request |
| `crossings/reliable_crossings*.csv.gz` | those with a reliable speed: `segment`, `track`, `locality_id`, `channel`, `speed`, `median_height`, `drive_hours` | CROWD | On request |
| `crossings/crossings_on_road.csv.gz`, `exact_rate_replay.csv.gz`, `speed_by_locality.csv` | speed on the road; speeds at both frame rates; counts per locality | CROWD | On request |
| `crossings/companions*.csv*` | `comp_primary`, `comp_strict`, `comp_loose`: walks with a companion under three rules | CROWD | On request |
| `footage/*` | draw of footage, frame rates, frame ranges, segments left out, videos with a doubtful frame rate or playback speed, analysed localities | CROWD | On request |
| `step_frequency/segment_stats_*.csv.gz`, `tracks_*.csv.gz` | step frequency per segment (`n_valid`, sums `c`, `c2`) and per track (`cad_hz`, `q`, `dur_s`, `med_h`, `crosser`) for the first (v1), chosen (v2) and strict definition | CROWD | On request |
| `step_frequency/` other files | locality means, tables and results per definition; candidate definitions and their criteria; synthetic tracks; early box speeds | CROWD | On request |
| `step_frequency/waymo_tracks.csv` | step frequency (`cad`, `q`) and lidar speed (`ref`) of 193 tracks | Waymo Open Dataset, non-commercial licence | to be decided |
| `city_size/*`, `wealth/*` | `rows_`, `localities_`, `composition_`, `controls_` and `results_` per measure; income rows | CROWD | On request |
| `lidar/waymo/*`, `lidar/waymo_*`, `lidar/lidar_response*` | Waymo tracks: boxes, features, estimates and lidar speeds; the frozen speed model; results | Waymo Open Dataset, non-commercial licence, <https://waymo.com/open/terms> | to be decided |
| `lidar/av2/*`, `lidar/av2_*`, `lidar/comparison.json` | the same for Argoverse 2 | Argoverse 2 Sensor Dataset, CC BY-NC-SA 4.0 | to be decided |
| `lidar/dashcam_*`, `lidar/conversion_constants.json` | response of the speed model on 21,441 crossings; conversion constants | CROWD | On request |
| `field/bornstein_1976.csv`, `wiseman_2006.csv`, `levine_1999.csv` | walking speeds measured in the field, typed from the sources named in each file | the publications and press reports | to be decided |
| `field/` other files | matching of the field places to localities (made by hand before any comparison) and results | CROWD | On request |

The MIT licence of the code does not cover the input files.

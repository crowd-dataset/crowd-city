# Data behind the figures of the paper

Inputs of `utils/plotting/paper_figures.py` (`python -m utils.plotting.paper_figures` from the repository root).
Every row is a locality, a class of localities, or one pedestrian track of a public lidar data set reduced to two
numbers. There are no channel or recording identifiers; only `segments_analysed.csv.gz` names videos.

Names used in all files: `speed` is the crossing speed (model estimate, m/s), `step_frequency_crossers` and
`step_frequency_footpath` the step frequency (Hz) of people crossing the road and of people on footpaths. `_lo` and
`_hi` are the ends of 95% confidence intervals.

| File | Rows | Columns |
|---|---|---|
| `sample_localities.csv` | localities with analysable footage | `locality`, `country`, `lat`, `lon`; `ucdb_pop` population of the GHSL urban centre (2020), empty or 0 if not matched; `population_locality` population in `mapping.csv`; `lpop_ghsl` log10 of `ucdb_pop`; per measure `tracks_*` number of tracks and `in50_*` whether the locality has at least 50 |
| `localities_speed.csv`, `localities_step_frequency_crossers.csv`, `localities_step_frequency_footpath.csv` | localities with at least 50 tracks | `locality`, `country`, `iso3`, `mean` of the measure, `n` tracks, `lpop_ghsl` |
| `city_size_slopes.csv` | measure and specification | `measure`; `spec`: pooled, within country or with GDP per head, each with GHSL (`_ghsl`) or mapping (`_map`) population; the slope on log10 population as a share of the classic relation: `share` (speed), `share_lit` and `share_lidar` (step frequency, with the exponent from the literature or from lidar) |
| `agreement_crossers.csv`, `agreement_footpath.csv` | localities with at least 50 tracks in both measures | locality means `speed` and `step_frequency` |
| `lidar_speed_waymo.csv`, `lidar_speed_av2.csv` | pedestrian tracks | `lidar` speed from the lidar boxes and `model` estimate from the video (m/s) |
| `lidar_step_frequency_waymo.csv`, `lidar_step_frequency_av2.csv` | pedestrian tracks | `lidar` speed (m/s) and `step_frequency` from the video (Hz) |
| `segments_analysed.csv.gz` | footage drawn for the paper (not used by the figures) | `video_id` on YouTube; `start_s`, `end_s` the part of the video; `locality`, `country`; `processed` 0 for segments left out because processing failed (460; one more had no readable detection file and is not listed) |
| `land_110m.csv` | vertices of the land outlines of the map | `ring`, `lon`, `lat` |
| `results.json` | | summary estimates drawn or printed in the figures: conversion of the speed estimate to real units, exponent linking step frequency to speed, the classic relation (Bornstein and Bornstein 1976), agreement of the measures, and per measure the population classes, reliability, variance components and controls |

## Sources and licences

The MIT licence of the code does not cover the files below.

- **Urban-centre population** (`ucdb_pop`, `lpop_ghsl`): GHS Urban Centre Database R2024A, version 1.2, European
  Commission, Joint Research Centre, <https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd>; reuse is allowed
  with acknowledgement of the source.
- **Land outlines**: Natural Earth, 1:110m land; public domain
  (<https://www.naturalearthdata.com>).
- **`lidar_*_waymo.csv`**, and the Waymo part of `results.json`: This dataset was made using the Waymo Open Dataset,
  provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at
  <https://waymo.com/open/terms>, and your access and use of such work are governed by the terms and conditions
  therein.
- **`lidar_*_av2.csv`**, and the Argoverse 2 part of `results.json`: derived from the Argoverse 2 Sensor Dataset,
  © 2021 Argo AI, LLC, and shared under the same licence, CC BY-NC-SA 4.0
  (<https://creativecommons.org/licenses/by-nc-sa/4.0/>).
- **All other values** are estimates of this project from the CROWD dataset; `population_locality` and the coordinates
  are those of CROWD's `mapping.csv`, [version of 28 October 2026](https://github.com/crowd-dataset/crowd/blob/b599b9679e6fcff2bef666e56c102c6210dfc0db/mapping.csv).

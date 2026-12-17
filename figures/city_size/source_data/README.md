# Data behind the figures of walking pace and city size

`analysis.py` writes these files together with the figures. Every row is a locality, a class of localities, or one pedestrian of a public lidar dataset reduced to two numbers.

`speed` is crossing speed (model estimate, m/s); `step_frequency_crossers` and `step_frequency_footpath` are the step frequency (Hz) of people crossing the road and of people on footpaths. `_lo` and `_hi` are the ends of 95% confidence intervals.

| File | Rows | Columns |
|---|---|---|
| `sample_localities.csv` | localities with footage | `locality`, `country`, `lat`, `lon`; `ucdb_pop` population of the urban centre (2020), empty or 0 if not matched; `population_locality` population in `mapping.csv`; `lpop_ghsl` log10 of `ucdb_pop`; per measure `tracks_*` number of tracks and `in50_*` whether the locality has at least 50 |
| `localities_speed.csv`, `localities_step_frequency_crossers.csv`, `localities_step_frequency_footpath.csv` | localities with at least 50 tracks | `locality`, `country`, `iso3`, `mean` of the measure, `n` tracks, `lpop_ghsl` |
| `city_size_slopes.csv` | measure and specification | `measure`; `spec`: pooled, within country or with GDP per head, each with GHSL (`_ghsl`) or mapping (`_map`) population; the slope on log10 population as a share of the classic relation: `share` (speed), `share_lit` and `share_lidar` (step frequency, with the exponent from the literature or from lidar) |
| `agreement_crossers.csv`, `agreement_footpath.csv` | localities with at least 50 tracks in both measures | locality means `speed` and `step_frequency` |
| `lidar_speed_waymo.csv`, `lidar_speed_av2.csv` | pedestrians | `lidar` speed and `model` estimate from the video (m/s) |
| `lidar_step_frequency_waymo.csv`, `lidar_step_frequency_av2.csv` | pedestrians | `lidar` speed (m/s) and `step_frequency` from the video (Hz) |
| `results.json` | | estimates drawn or printed in the figures |

Sources and licences, including the non-commercial terms of the lidar values (Waymo Open Dataset, Argoverse 2): [`results/full_run/README.md`](../../../results/full_run/README.md#sources-and-licences).

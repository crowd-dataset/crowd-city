# Stored results of the full run

`analysis.py` reads these tables where its own run cannot supply a quantity: without the detection files, with detections of only some localities, or where the lidar datasets or other sources are needed. The log names the file behind every table and value.

The full run analysed 51,601 segments of dashcam video (18,001 hours) from the [CROWD dataset](https://github.com/crowd-dataset/crowd), with the [mapping of 28 October 2026](https://github.com/crowd-dataset/crowd/blob/b599b9679e6fcff2bef666e56c102c6210dfc0db/mapping.csv). The locality numbers here (`id`, `loc`, `locality_id`) are those of that version, stored in `localities/mapping.csv.gz`. They differ from the numbers in the `mapping.csv` of this repository: match localities by `locality`, `state` and `iso3`, never by number.

A segment (`segment`, `stem`) is `<video id on YouTube>_<start second>_<frame rate>`. Crossing speed (`speed`, `speed_P`) is the estimate of the speed model in m/s; step frequency (`cad_hz`) is in Hz.

| Folder | Content |
|---|---|
| `localities/` | the mapping; the urban centre of each locality and its population (`ucdb_*`); GDP per head in the year of the footage; `worldpop_radius.csv.gz`: people within 2, 5 and 10 km of each locality's point (`worldpop_2km`, `worldpop_5km`, `worldpop_10km`) |
| `economy/` | GDP per head and income groups of countries |
| `footage/` | the segments drawn, analysed and left out; frame rates and frame ranges. `segments_analysed.csv.gz`: `video_id`, `start_s`, `end_s`, `locality`, `country`, and `processed` 0 for 460 segments whose processing failed |
| `crossings/` | every crossing the road rule counted (`picks`), those with a reliable speed (`reliable_crossings`), their speed on the road only, companions (of crossers and of footpath pedestrians), persons per minute of every segment, and the comparison of exact and rounded frame rates (`*_name_rate`, `exact_rate_replay`) |
| `step_frequency/` | valid step frequencies per pedestrian (`tracks_v2`) and per segment; the candidate definitions and how each met the criteria. `v1` is the first definition, `v2` the one used, `strict` a stricter one |
| `city_size/`, `wealth/` | slopes on city size, controls and income from a separate calculation, with which `analysis.py` compares its own |
| `small_settlements/` | the extension to settlements below 50,000: segments, valid step-frequency readings and crossings of the added localities; `traffic.csv.gz`: vehicles (cars, motorcycles, buses, trucks) per minute of footage in each segment, from the box files |
| `field/` | comparison with walking speeds measured in the field: correlations only, and the table of the classic study of 1976 |
| `lidar/` | accuracy of the two measures against lidar: results over all pedestrians, constants, and two numbers per pedestrian (lidar speed beside the speed or step frequency from the video) with the split of the validation and a recording number (no identifier); pedestrians walking along the street against lidar (`footpath_lidar.csv`); the dashcam response by city-size class |
| `robustness/` | `planted_effect.csv`: the slope of crossing speed on city size after a relation with city size was planted into the data (each segment played faster or slower in proportion to its locality's log10 urban-centre population, 0, 5 and 19.7 % per tenfold), speeds recomputed and analysed as in the main analysis |
| `reviews.json` | facts recorded by hand, such as the result of the manual review of crossings, each with its source |

The programs that made these tables are in [`tools/full_run/`](../../tools/full_run/README.md); `tools/store_full_run.py` keeps the columns that the analysis reads.

## Sources and licences

The MIT License of the code does not cover the files below.

- **Waymo Open Dataset** (`lidar/*waymo*`, and the Waymo part of the other files in `lidar/`): This dataset was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at [waymo.com/open/terms](https://waymo.com/open/terms), and your access and use of such work are governed by the terms and conditions therein.
- **Argoverse 2** (`lidar/*av2*`, and the Argoverse 2 part of the other files in `lidar/`): derived from the Argoverse 2 Sensor Dataset, © 2021 Argo AI, LLC, and shared under the same licence, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- The lidar files hold no images, positions, times or recording identifiers, and are for non-commercial use only.
- **Urban centres** (`ucdb_*` in `localities/ghsl_match.csv.gz`): GHS Urban Centre Database R2024A, version 1.2, European Commission, Joint Research Centre, <https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd>; reuse is allowed with acknowledgement of the source.
- **GDP per head and income groups** (`economy/`, `localities/gdp_per_head.csv.gz`): World Bank, World Development Indicators and country classification, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). For 39 localities without a World Bank value, GDP per head was calculated from the World Economic Outlook of the International Monetary Fund; `gdp_ppp_source` marks them.
- **Gridded population** (`localities/worldpop_radius.csv.gz`): WorldPop (www.worldpop.org), University of Southampton and partners (2018), Global High Resolution Population Denominators Project, 2020 unconstrained global mosaic at 1 km, <https://dx.doi.org/10.5258/SOTON/WP00647>, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Classic study** (`field/bornstein_1976.csv`): Bornstein, M. H. and Bornstein, H. G. (1976). The pace of life. *Nature* 259, 557–559, <https://doi.org/10.1038/259557a0>.
- **Land outlines** (`reference_data/land_110m.csv`): Natural Earth, public domain, <https://www.naturalearthdata.com>.
- **All other values** are estimates of this project from the CROWD dataset.

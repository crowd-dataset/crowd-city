# Walking pace in small settlements: protocol of the second stage (video windows)

[Back to the README](../README.md)

Written on 2026-12-23, after the first stage (box files only; [its protocol](protocol_small_settlements.md)) had been
completed and before any video of a new locality was read for this stage. Its sha256 and time are recorded outside the
repository when it is fixed; any later change is listed under "Deviations" with its date and reason.

## Question

Below 50,000 inhabitants, do pedestrians cross the road more slowly than in large cities, and do pedestrians walking
along the street (footpath walkers) step less often? The first stage found a lower step frequency in the smallest
settlements from the box files alone, where crossers and footpath walkers could be told apart only by the box rule.
This stage reads the video windows of the crossings, so that the road-surface rule, the camera-motion checks and the
crossing-speed model of the main analysis can be applied, as in the main analysis.

## Known before this protocol

- All results of the main analysis, and the first stage's protocol and its known-before list.
- **First stage, outcomes as its protocol specifies** (step frequency, all valid pedestrians, 2,954,544 person tracks
  with a settlement size, 417,241 valid readings; new localities and the main sample from box files, whole-number frame
  rate). Differences from settlements of 1 to 5 million, pooled (within countries): below 1,000 -3.38 % [-4.55, -2.20]
  (-3.51 %); 1,000 to 5,000 -3.17 % (-3.41 %); 5,000 to 20,000 -1.93 % (-2.25 %); 20,000 to 50,000 -1.50 % (-1.57 %);
  50,000 to 200,000 -0.79 % (-1.07 %); 200,000 to 1 million +0.62 % (-0.22 %); above 5 million +0.17 % (+0.06 %). Slope
  per tenfold size below 50,000 (O2) +1.33 % [0.42, 2.25] (within countries +1.38 %); up to 3 million +0.66 %; over all
  sizes +0.56 %; two slopes with a knot at 50,000: +1.99 % below, +0.43 % above, difference -1.52 % [-2.99, -0.03].
  Decision rule 2 (smaller settlements slower) held; the 1976 relation was excluded below 50,000 with the elasticity
  3.40 (upper limit 38.8 % of it) but not with 8.88 (101.4 %). Comparability of box-only other walkers with the main
  analysis's footpath walkers: r = 0.98 over 448 localities, mean difference +0.57 %. With localities weighted equally
  the drop was smaller and confined to settlements below 1,000 (-2.46 % [-3.93, -0.96]).
- **First stage, exploratory follow-up** (defined after its results, on 23 December 2026): the drop below 5,000
  against settlements of 200,000 or more appeared within countries in Africa (-5.8 %), Asia (-2.5 %), Europe (-3.9 %),
  North America (-3.0 %) and South America (-4.7 %), not in Oceania (0.0 %), and was uncertain in lower-middle-income
  countries (-2.3 % [-5.6, +1.1]); in all 12 countries with enough village and city readings (all high income) villages
  were slower. It did not shrink when crowding, time of day, box size, the share of riders or the upload year were
  added (-5.0 % with all five) and held within channels (-3.2 % [-4.0, -2.4]; -3.2 % among the 173 channels that film
  both). The share of readings rejected only for a spectral peak below 1.40 Hz was 1.6 to 1.8 % in every size class;
  villages had fewer valid readings (12.9 % against 18.4 %), mainly through lower quality. By deciles of settlement
  size the curve rose to about 300,000 inhabitants when weighted by pedestrians and was nearly flat above 20,000, with
  50,000 to 1 million slightly above 1 to 5 million, when localities were weighted equally.
- In the main analysis, crossing speed was lower in the 6 urban centres below 100,000 inhabitants (-6.4 %).
- The speed model passes on a fraction K = 0.357 (95 % interval 0.254 to 0.470) of a real difference in walking speed
  (lidar check of the main analysis); a second speed model without inputs relative to the segment's other pedestrians
  exists in the main analysis (`tools/full_run/speed_model/`).
- Counts known when this protocol was written: 2,122 segments of new localities below 50,000 hold at least one
  box-rule crosser (8,722 box-rule crossers, 1,547 localities, 153 countries, 1,912 videos; 558 / 830 / 734 segments
  in the classes below 5,000 / 5,000 to 20,000 / 20,000 to 50,000). No road-surface label, camera-motion value or
  crossing speed of any new locality had been computed.

## Data

- **New localities**: the new localities of the first stage (same selection, same mapping of 28 October 2026) with
  settlement size S below 50,000 (S as in the first stage: population of the matched urban centre, otherwise the listed
  population). All their segments enter the box rule and the step frequency; the video is read only for the segments
  that hold a box-rule crosser.
- **Reference**: the stored production values of the main analysis (crossings with a reliable speed and step frequency
  of its footpath walkers and crossers, `results/full_run/`). The main sample is not run again. This is comparable
  because the second stage runs the same code with the same frozen settings, models and calibration as the main
  analysis on the same kind of input (CROWD box files and the same video files); check 1 below shows this on main-sample
  segments before the full pass.
- **Video**: the CROWD video files (720p mp4) of the lin4080 file host, read in windows around the crossings, as the
  main analysis read them. Only the bytes of the windows are read.

## Measures

- **Crossings**: the road-surface rule of the main analysis (SegFormer-B2 road labels at the pedestrian's feet, the
  static-reference and camera-motion checks), on the box-rule crossers, with the configuration of the main analysis's
  final pass (exact frame rate of the video, CROWD timing helper through `utils/core/box_frames.py`).
- **Crossing speed**: the frozen production speed model and its reliability rule (crossings with a valid speed;
  drives longer than 4.5 h left out), as in the main analysis. Also with the second (absolute) speed model.
- **Step frequency**: the production code and validity rule v2 as in the first stage, at the exact frame rate of the
  video (as the main analysis's stored tables), for **footpath walkers** (valid readings of pedestrians the road rule
  does not count as crossers) and **crossers** (the road rule's crossers).

## Checks before the full pass

1. **Reproduction on the main sample**: the stage-2 code is run, with a new and empty road-label store, on the
   segments with stored crossings of the two regression localities of the first stage (St. Augustine, USA, id 127, and
   Hamburg, Germany, id 2252) and on 30 main-sample segments with stored crossings drawn at random (seed 20261224). It
   must reproduce the stored crossings (same track ids picked by the road rule), their validity and speed, and the
   stored step frequencies and crosser flags. Agreement is reported as shares; a crossing speed that differs by more
   than 0.01 m/s, or a road-rule decision that differs in more than 2 % of box-rule crossers, stops the pass until the
   difference is explained.
2. **Same box-rule crossers**: the box-rule crossers that this stage finds in the new segments equal those of the
   first stage.

No crossing speed or step frequency of a new locality is tabulated by size before this protocol is time-stamped;
counts of crossings and of failed reads are allowed for monitoring.

## Size classes

S below 5,000; 5,000 to 20,000; 20,000 to 50,000 (new localities), against the main analysis's 1 to 5 million
(reference); settlements of 200,000 or more as a second reference (check). The minimum of the first stage applies
(per measure: 200 pedestrians from 20 localities in 5 countries; otherwise merged with the neighbour nearer to the
reference).

## Models

As in the first stage: primary least squares on the log of the measure with standard errors clustered by country;
checks: mixed model (random intercepts for country, locality and video), within countries (country fixed effects),
within channel (channel fixed effects), localities with at least 10 pedestrians weighted equally.

## Outcomes

For crossing speed (production model; also divided by K; also with the absolute model) and for the step frequency of
footpath walkers (and, secondary, of crossers):

- **S1**: difference of each class from the reference, in per cent, with 95 % intervals, pooled and within countries.
- **S2**: slope per tenfold S below 50,000 (new localities with the reference added at its own S), pooled and within
  countries.
- The share of box-rule crossers counted by the road rule and the share with a reliable speed, by class (descriptive).

## Decision rules (crossing speed, production model)

- **(a) Confirms** the village drop if the class below 5,000 is below the reference with a 95 % interval wholly below
  zero, pooled and within countries.
- **(b) Contradicts** it if the 95 % interval of the difference of the class below 5,000, divided by K, lies wholly
  above -2 % of the mean crossing speed.
- **(c)** Otherwise **inconclusive**.

The step frequency of footpath walkers is reported with the same outcomes; it has no separate decision rule.

## Deviations

None so far. Any change after the time stamp is listed here with its date and reason.

# Walking pace in small settlements: protocol of the first stage (box files only)

[Back to the README](../README.md)

Written on 2026-12-23, before any detection file of the new localities was read or processed, and changed once on the
same day before any step frequency of a new locality was tabulated or looked at (see "Changes before the time stamp").
Its sha256 and time are recorded outside the repository when it is fixed; any later change is listed under
"Deviations" with its date and reason.

## Question

Does walking pace fall in settlements below 50,000 inhabitants, as the relation of Bornstein and Bornstein (1976)
implies? Their relation came from 15 places of 365 to 2.6 million inhabitants, 6 of them below 50,000. The main
analysis covers 983 localities, most of them large; this extension adds the localities with car footage in CROWD that
the main analysis left out and that lie outside any urban centre or in urban centres below 200,000 inhabitants.

## Known before this protocol

- All results of the main analysis.
- In the main analysis, the 6 urban centres below 100,000 inhabitants had a lower crossing speed (-6.4 %) and no
  difference in step frequency.
- In a check of 23 December 2026, the localities of the main analysis outside urban centres (21 with crossers, 11 with
  footpath walkers, by the thresholds of the main analysis) had mean step frequencies 0.4 % and 1.65 % below the grand
  mean.
- In a check against lidar of 23 December 2026 (two public driving datasets; pedestrians whom the box rule does not
  count as crossing; 219 valid readings), step frequency rose with lidar speed (rank correlation +0.49). Between these
  pedestrians the elasticity of speed to step frequency was 8.88 (95 % interval 6.04 to 13.21) over all speeds, against
  3.40 between crossing pedestrians. A first, exploratory look attributed the difference to slow movers below
  0.8 m/s, whose steps the validity rule cannot read (it accepts 1.40 to 2.60 Hz).
- In the main analysis the share of valid step-frequency readings falls with city size (footpath walkers: by 1.84
  percentage points per tenfold population).
- The pilot of this protocol (two new localities, check 2 below) gave 1 valid reading among 174 person tracks; the
  regression test (check 1) passed.
- No value of step frequency of any new locality had been tabulated or looked at. Counts of segments, footage hours and
  localities by listed population were known (they defined the selection below).

## Data

- **Mapping**: CROWD mapping of 28 October 2026 (CROWD commit b599b967), as in the main analysis; urban centres:
  GHS-UCDB R2024A, matched as in the main analysis (`results/full_run/localities/ghsl_match.csv.gz`).
- **New localities** (made by `tools/full_run/small_settlements/selection.py`): (a) localities outside any urban centre
  (match `unmatched`) that the main analysis did not analyse; (b) localities matched to an urban centre of fewer than
  200,000 inhabitants that the main analysis did not analyse. "Analysed" = the 983 localities of
  `results/full_run/footage/analysed_localities.json`. Car footage only (`vehicle_type` 0), as in the main analysis;
  only segments that have a CROWD detection file (box file). All their footage is used (no locality has more than the
  200 h limit of the main analysis).
- **Main sample**: the segments of the step-frequency tables of the main analysis, from the same local detection files
  (Parquet copies of the box files) that the main analysis read.
- **Settlement size S**: the population of the urban centre for a locality matched to one (match `contains` or
  `nearest_within_10km`); otherwise the population listed for the locality in the mapping. The same rule for the new
  localities and the main sample. Localities without a positive listed population and outside any urban centre are left
  out.

## Measure

- **Step frequency** with the production code of the main analysis (`utils/step_frequency/`: confidence filter 0.7,
  duration limit of the segment, track pieces joined, times from the CROWD timing helper through
  `utils/core/box_frames.py`) and the frozen validity rule v2 (quality >= 20.58, spectral peak 1.40 to 2.60 Hz, first
  peak at least as strong as the second, track >= 3 s, median box height >= 0.08 of the frame height, riders left out
  at a rider share >= 0.2). Nothing is tuned on the new data.
- **Box-rule crossers**: a pedestrian counted as a crossing by the box-only crossing rule of the main analysis (the
  CROWD box detector with the frozen Waymo-tuned parameters, `Detection.pedestrian_crossing`), from the box file alone.
  The road-surface rule needs the video and is not part of this stage. **Other walkers**: every other pedestrian with a
  valid reading. Because the road-surface rule is missing, "other walkers" also contain pedestrians whom the road rule
  would have counted as crossers (in the main analysis 23 % of valid crossers were picked by the road rule only).
- **Frame rate**: the whole-number rate in the name of the box file (`<video>_<start>_<fps>`), for the new segments and
  the main sample alike, for the box rule and the step frequency. Reason: the exact rate of a video is known only for
  segments whose video was read in the main analysis; reading it for the new videos would need the video files, which
  this stage does not read. Using one source for both samples keeps them comparable. In the main sample the name rate
  is within 0.2 % of the exact rate for 97.8 % of segments with a known exact rate and more than 1 % off for 0.65 %;
  a 0.1 % rate error changes step frequency by 0.1 %. The box rule of the main analysis also used the name rate.
- **Per pedestrian** (one row per track): segment, video, track, locality id, ISO3, channel, duration, median box
  height, frame rate, pedestrians per minute in the segment (distinct person tracks after joining, per minute of
  analysed footage), time of day and upload year (mapping), step frequency, validity, box-rule crosser flag.

## Checks before any outcome

1. **Regression test** (before the full pass). On the segments of two localities of the main sample fixed here,
   St. Augustine, USA (mapping id 127) and Hamburg, Germany (mapping id 2252): (a) the box-rule track ids of every
   segment equal those stored by the main analysis; (b) run with the frame-rate source of the main analysis (exact rate
   where known, else the name rate), the pass reproduces every stored valid track (`tracks_v2`) with the same track id,
   the same validity and a step frequency within 0.001 Hz (the spectrum grid is 0.01 Hz, so this means the same value);
   (c) with the name rate, the differences are reported. If (a) or (b) fails, the full pass is not started until the
   difference is explained.
2. **Pilot**: Quan Lạn, Vietnam (id 10028) and Altshausen, Germany (id 5266), end to end: processing rate and share of
   valid readings only.
3. **Comparability** (main sample only, allowed before this protocol's time stamp): for every main-sample locality with
   at least 50 valid tracks in both groups, the mean step frequency of the box-only other walkers against that of the
   footpath walkers of the main analysis: Pearson correlation and mean difference. If the correlation is below 0.9,
   the analysis stops and the difference is reported before any outcome is computed.

4. **Same detection files** (main sample only): for 50 segments of the main sample drawn at random (seed 20261223),
   the detection file now on the file server is compared with the local copy that the main analysis read (rows, track
   ids, boxes). Differences other than the documented trimming of files to their segment are reported before any
   outcome is computed.

Until this protocol is time-stamped, no class mean, slope, plot or summary of step frequency by settlement size,
population or locality is computed for the new localities; counts of tracks and of valid readings are allowed for
monitoring.

## Populations

- **Primary**: all pedestrians with a valid reading (needs no classification of crossers).
- **Secondary**: other walkers; box-rule crossers.

## Size classes

S below 5,000; 5,000 to 20,000; 20,000 to 50,000; 50,000 to 200,000; 200,000 to 1 million; 1 to 5 million
(reference); above 5 million (lower bounds inclusive). A class needs at least 200 valid pedestrians from at least 20
localities in at least 5 countries in the primary population; otherwise it is merged with its neighbour nearer to the
reference class, until every class meets the minimum. The classes fixed this way are used for all populations and
models. Settlements below 1,000 are shown as a class of their own (split from the lowest class) only if they meet the
same minimum.

## Models

New localities and main sample together, one row per valid pedestrian.

- **Primary**: least squares, log step frequency on the class indicators (O1) or on log10 S (slopes), standard errors
  clustered by country.
- **Checks**: (i) mixed model with random intercepts for country, locality and video; (ii) localities with at least 10
  valid pedestrians, each locality weighted equally; (iii) country fixed effects (within countries); (iv) added
  covariates: log median box height, frame rate, time of day, log pedestrians per minute, upload year, box-rule crosser
  flag (primary population only); (v) daytime footage only; (vi) degree of urbanisation in place of S: the class of
  the GHS-SMOD grid (1 km, epoch 2020) at the coordinates of the locality, grouped into rural (classes 11 to 13), towns
  and suburbs (21 to 23) and urban centre (30), with urban centre as the reference, pooled and within countries. It
  guards against errors in the listed populations of small places. If the grid cannot be obtained in time, this check
  is added later and marked as such.

## Outcomes

- **O1**: difference of each class from the reference class, in per cent, with 95 % intervals.
- **O2**: slope per tenfold S among settlements below 50,000.
- **O3**: slope for S up to 3 million (the range of the 1976 study).
- **O4**: slope over all S.
- **O5**: O2 to O4 within countries (country fixed effects).
- **O6**: two slopes in log10 S with a knot at 50,000, and their difference.
- Slopes are also given as shares of the 1976 relation (0.86 ft/s per tenfold population, at the mean crossing speed
  of the main analysis, as there), converting step frequency to speed with the elasticities 2.17 (within persons),
  3.40 (between the crossing pedestrians of the lidar datasets) and, as the conservative conversion, 8.88 (between the
  pedestrians of the lidar datasets who were not crossing, at all speeds).
- **O7**: check (vi), the difference of rural localities and of towns and suburbs from urban centres. It has no part
  in the decision rules.
- The share of valid readings among person tracks in each size class (descriptive).
- The smallest slope O2 detectable with 80 % power at the two-sided 5 % level (2.80 standard errors of O2).

## Decision rules

1. Below 50,000 the 1976 relation is **excluded** if the upper 95 % limit of O2, converted with 3.40, is below 100 % of
   it; **clearly excluded** if below 50 %. Both verdicts are also given with the conservative conversion (8.88); a
   verdict that holds with 3.40 only is reported as holding with 3.40 only.
2. Smaller settlements are **slower** if the 95 % interval of O2 lies wholly above zero both pooled and within
   countries, or if the class below 5,000 lies wholly below the reference class both pooled and within countries. The
   claim is then that pace levels off with size.
3. **No relation down to villages** if rule 1 holds and rule 2 does not.
4. Otherwise the result below 50,000 is **inconclusive** and is reported as such.

## Not in this stage

Road-surface labels (the exact footpath and crosser groups of the main analysis), camera motion and crossing speed;
they need the video files.

## Changes before the time stamp

First fixed at 14:02 CET on 23 December 2026 (sha256
dd33cb3518cf69f5805061558a338562a4817c3b66b2389ec2d4957797207404), before any detection file of the new localities was
read. Changed once, at about 14:25 CET on the same day, while the pass over the new detection files was running and
before any step frequency of a new locality had been tabulated or looked at:

- "Known before this protocol": the lidar check of the same day, the share of valid readings by city size, the pilot
  and the regression test were added.
- The conservative conversion (8.88) was added to the outcomes and to decision rule 1, because the lidar check showed a
  weaker response of step frequency to speed among pedestrians who are not crossing.
- Check 4 (same detection files), model check (vi) with outcome O7, the rule for localities without a listed
  population and the share of valid readings by size class were added.

## Deviations

None so far. Any change after the time stamp is listed here with its date and reason.

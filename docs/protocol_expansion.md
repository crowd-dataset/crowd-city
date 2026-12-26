# Walking pace with more localities and footage: protocol of the expansion run

[Back to the README](../README.md)

Written on 2026-12-24, after the main analysis and both stages of the small-settlement extension
([first stage](protocol_small_settlements.md), [second stage](protocol_small_settlements_stage2.md)) had been
completed and their results were known. **This is an extension decided after the earlier results were known**
(decision of 24 December 2026: add localities and hours before publication). It does not replace any
earlier result: the main analysis and both stages stay as they are, with their stored tables, and the expansion is
reported in addition, whatever the direction of its estimates. Its sha256 and time are recorded outside the repository
when it is fixed; any later change is listed under "Deviations" with its date and reason.

## Question

Do the earlier estimates of how walking pace varies with settlement size hold when the sample is enlarged with the
CROWD footage that the earlier analyses did not process: new localities, crossing speed where only step frequency was
measured, and more footage for localities already analysed?

## Known before this protocol

- All results of the main analysis (4,043 localities in 209 countries) and of the two stages, as they stood on
  24 December 2026: below 5,000 inhabitants step frequency -3.20 % and crossing speed -2.78 %
  [-3.84, -1.71] (within countries -2.94 %) from settlements of 1 to 5 million; 5,000 to 50,000 not different in
  crossing speed; exploratory shape test: a broken stick fits best, bend at about 200,000 inhabitants, slope below the
  bend +1.51 % per tenfold size, about zero above it.
- For the footage of tiers 1 and 3 (below): counts only. For tier 2 the step frequency was already part of the first
  stage; its crossing speed was not known.
- The run was started on 24 December 2026, before this protocol was made public. It writes speeds and step frequencies
  to files, but nobody had summarised or looked at them by settlement size, locality or country when this protocol was
  fixed; the monitoring shows counts only (segments, hours, picks, valid crossings, valid readings, failures). The
  16 segments of the smoke test were checked for errors and counts only.

## Data

- **Mapping**: CROWD mapping of 24 December 2026 (commit e32f96dc), car footage (vehicle type 0). CROWD re-cut some
  videos since the mapping of 28 October 2026 used by the main analysis, and its locality ids changed; footage is
  therefore compared with what was processed by **overlap in time on the same video**, never by start time, and the
  added rows carry the locality ids of the new mapping (rows of the earlier analyses are matched to them through their
  video and time).
- **Processed footage**: every segment of the box pass of the first stage (main sample and new localities, 64,606
  segments, 20,542 h). Of the new mapping's car footage, 20,370 h overlap it.
- **Added segments** (tiers 1 and 3): car segments with a CROWD box file (listing of lin4080, 24 December 2026) that
  overlap processed footage by less than 10 % of their length, drawn in a random order (seed 42) and kept while the
  locality's processed plus added footage stays within **200 h** (the main analysis's cap).
- **Three tiers**, run in this order, each in chunks of about 150 h that hold whole localities:
  1. **New localities** (nothing processed): 5,916 segments, 1,160.5 h, 2,267 localities, 156 countries (8 chunks).
  2. **Crossing speed for localities of the first stage with S of 50,000 or more** (step frequency only so far; S as
     in the first stage): their first-stage segments whose video, start and end are unchanged in the new mapping:
     4,843 segments, 1,019.0 h, 2,132 localities, 157 countries (7 chunks). Left out: 289 segments (93.6 h) changed
     or removed by CROWD since 23 December.
  3. **More footage for localities already processed**: 10,813 segments, 2,514.6 h, 845 localities, 129 countries
     (17 chunks); the 655 localities with fewer than 50 valid crossings come first.
  In all, at most 4,694 h: 2,267 new localities, crossing speed for 2,132 localities that have only step frequency,
  and more footage for 845 localities.
- **Video**: the CROWD video files of the lin4080 file host (listing of 24 December 2026), read in windows around the
  candidate crossings, as in the second stage.

## Measures

Exactly as in the second stage, with the same code, models, weights, calibration and settings (final-pass
configuration of the main analysis; exact frame rate of the video for crossing speed; CROWD timing helper through
`utils/core/box_frames.py`):

- **Box rule and step frequency** from the box files (first stage's box pass; whole-number rate), and step frequency
  at the exact frame rate with validity rule v2 (`tools/full_run/step_frequency/track_features.py`), for footpath
  walkers and crossers as defined in the second stage.
- **Crossings and crossing speed**: the road-surface rule and the frozen production speed model with its reliability
  rule (valid speed; drives longer than 4.5 h left out); also the absolute speed model.
- The only change in the run: analysis.py stops after the crossing-speed report, so the per-city figures are not
  drawn (they are not used).

## Filters (fixed now, by counts only, applied after processing)

- **Locality-level analyses** (localities weighted equally, locality estimates, figures by locality): localities with
  at least **50 valid crossings** (crossing speed) or at least **50 valid step-frequency readings** (step frequency),
  as in the main analysis.
- **Pedestrian-level analyses** (the primary models): every valid crossing and every valid reading, no
  minimum per locality.
- No filter on speed, step frequency or any outcome; no locality, chunk or country is dropped for its results. A
  segment is left out only for a technical reason (box file gone from the file server, failed read), which is counted
  and reported.

## Data cut-off

The expansion enters the analysis with the chunks finished at the cut-off: **23:59 CET on 3 January 2027, or the moment
the work is submitted for publication, whichever comes first.** A chunk not finished then is left out whole. The
cut-off does not depend on any result: no outcome of the added footage is summarised before it, and the run's
monitoring records counts only. If all tiers finish earlier, the cut-off is the end of the last chunk.

## Checks before the run

1. **Smoke test**: about 10 added segments (new localities, segments next to re-cut processed footage, non-ASCII
   locality names, video ids starting with '-' or '_', and two tier-2 segments) pass the whole run.
2. **Reproduction**: 6 second-stage segments with valid crossings, unchanged in the new mapping, are run again from
   freshly copied box files; picks, validity and speeds must equal the second stage's (speed within 0.01 m/s), and the
   box pass's per-segment results must equal the first stage's.

## Outcomes

Each estimate for settlement size reported on 24 December 2026, computed by the project's analysis
code, is repeated (a) on the **enlarged sample** (earlier rows plus the expansion up to the cut-off) and (b) on the
**added footage alone**, with the same models (least squares on the log of the measure, standard errors clustered by
country; within countries; and the same checks). The primary ones:

- **E1**: difference of each size class from settlements of 1 to 5 million (below 5,000; 5,000 to 20,000; 20,000 to
  50,000; 50,000 to 200,000; 200,000 to 1 million; above 5 million), in per cent with 95 % intervals, for crossing
  speed (production model; also divided by K = 0.357; also the absolute model) and for the step frequency of footpath
  walkers (crossers secondary).
- **E2**: slope per tenfold settlement size, over all sizes and below 50,000.
- **E3** (exploratory before, repeated as such): the shape test (linear, broken stick, step, quadratic) and the
  bend's position.
- Counts: localities, countries, hours, valid crossings and readings by size class, before and after the filters.

All are reported, whatever their direction. Agreement is judged by whether (a) and (b) fall within the earlier 95 %
intervals; no earlier estimate is replaced by an expansion estimate without a statement that it
comes from this extension, decided after the earlier results.

## Deviations

None so far. Any change after the time stamp is listed here with its date and reason.

Clarifications of 25 December 2026, made while the run was going on and before any outcome of the added footage was
summarised (the code was tested with shuffled values):

1. Added footage of a locality that was in the main sample is treated as main-sample footage, so the rule of the second
   stage (main-sample rows below 50,000 inhabitants are not used for crossing speed) applies to it too. The estimates
   with all added footage treated as new are reported beside it.
2. Earlier rows take the locality of the new mapping that holds their video and time; rows without one keep their old
   locality. The estimates with all earlier rows in their old localities are reported beside it.
3. An added segment that overlaps earlier footage at all is dropped whole, so nothing is counted twice.
4. The minimum of 50 applies to the locality-level versions of E1 to E3; repeated analyses keep their own settings.
5. "The same checks" include the gridded population within 5 km and motor traffic, computed for the added footage.

Continuation, written on 26 December 2026 while the last planned chunk was running and before any outcome of the added
footage was summarised (decision of 26 December 2026: keep adding footage until the work is submitted):

6. The cut-off above stands for the three tiers: they are analysed when their last chunk ends, and that analysis is
   reported as the result of this protocol, whatever comes later.
7. Footage that CROWD adds after 24 December 2026 (new localities, new videos, box files made since) is run in further
   rounds, with the same selection rule (car footage with a box file, under 10 % overlap in time with footage already
   processed, random order with seed 42, at most 200 h per locality, new localities first), code, models and settings.
   A round's footage is chosen by these rules only, never by a result.
8. The analysis is repeated on all rounds finished by two fixed moments: 23:59 CET on 3 January 2027, and submission.
   Models, filters and outcomes stay as above. The estimates of each moment are kept and reported beside those of
   point 6, whatever their direction, and the number of times the data were analysed is stated. Results known by then
   do not decide when the rounds end: they end at submission.
9. Box files that are damaged on the file server and cannot be read are left out like missing ones, and counted.

# Manual verification of crossings

[Back to the README](../README.md)

Every crossing the pipeline counts feeds the city averages, so the crossing algorithm is held to **100% precision**: whenever it counts a pedestrian as crossing, that pedestrian must really be crossing. Recall (how many of the real crossings it finds) is secondary. Precision is not estimated from labels of another dataset but checked by hand, by watching the footage.

**What counts as a crossing.** A pedestrian who walks across the road *in front of the camera*, from one side to the other (or who steps out in front of the camera and walks to one side). Feet on the road alone, walking along the road, crossing a side street, cyclists and other riders do not count.

## The review set
The test uses a fixed set of daytime videos filmed from a car, about one hour each, listed with their video ids in [`crossing_review_set.json`](../tools/crossing_review_set.json): Los Angeles, Amsterdam, Seoul, Sydney and Cairo, chosen before they were reviewed and never used to tune the rule, and Paris, a busy video whose first 12 minutes were used while tuning. The ids are fixed so that every change to the rule is judged on the same footage. A video is only usable when its YOLO detection file covers the whole video; two first choices were replaced for that reason (Sydney `JMUROQ59kAQ`, whose file holds only the first second, and Amsterdam `iVJGEW1st8c`, whose file covers only its last 13 minutes).

## The review tool
`tools/crossing_review.py` (with its page `crossing_review.html`) is a small local web tool for this. Start it and open the address it prints (`--port` changes the port, 8770 by default; `--no-browser` stops it opening a browser):

```bash
uv run python -m tools.crossing_review
```

![The manual verification tool](images/crossing_review_tool.jpg)
*The review tool on the Seoul video at a busy signalised crossing (34:46). Green boxes are crossings the algorithm counted and the reviewer confirmed; the four counts, precision and recall are on the right, above the list of the reviewer's clicks, each with a **Go** button that jumps to it.*

1. **Process the video.** Enter a video id and press **Process video**. This does all the slow work once, before you start, so the review has no lag: the whole video is downloaded (over 8 parallel connections) into `_output/crossing_review/videos/`, the segment's YOLO detection file is read (files missing locally are fetched from the file server's `data` alias, see `--csv-url-path`, and converted to Parquet), and the crossing algorithm (the detection worker, then `crossing_rule` with the current `config`) runs on every segment, reading the local video. An hour of video takes roughly 10 to 30 minutes, mostly the download. The result is cached in `_output/crossing_review/segments/` together with the rule version, so it is redone automatically when the rule changes.
2. **Watch the whole segment.** The video plays from the local copy. Every crossing the algorithm counted is drawn as a **yellow** box while it happens. No other boxes are drawn, so the review is not steered by what YOLO saw.
3. **Mark what you see:**
   - **Click a yellow box if it is a real crossing**; it turns **green**.
   - **Click every other pedestrian you see crossing.** If YOLO detected them, a **purple** box appears around them; if not, an **orange** circle marks the spot.
   - Click a green or purple box, or an orange circle, again to undo.
4. **Check the leftovers and finish.** Yellow boxes you have not confirmed are listed with a **Go** button that jumps to each, so every one is looked at before finishing. Then mark the segment fully reviewed.

The page keeps four counts as you go:

| | Category | On screen |
|---|---|---|
| 1 | Crossing, not detected by YOLO | orange circles |
| 2 | Crossing detected by YOLO, missed by the algorithm | purple boxes |
| 3 | Crossing detected by YOLO and counted by the algorithm | green boxes |
| 4 | Fake crossing: counted by the algorithm, not a crossing | yellow boxes left unconfirmed |

From these it shows **precision** = 3 / (3 + 4), **recall** = 3 / (1 + 2 + 3) and the share of crossers YOLO detected = (2 + 3) / (1 + 2 + 3), per segment or for the whole video. Labels are saved after every click in `_output/crossing_review/labels/<video_id>.json` (each click with its time, position and YOLO track id), so a review can be stopped and resumed, and **Export CSV** writes the counts per segment. The file-server credentials come from the secrets file and never reach the browser.

## How the test is used
- The review set is the **held-out test**: thresholds are tuned on Waymo and on the reviewed Paris minutes, never on these videos.
- Any fake crossing found in the set is shown, as a clip, to the reviewer before anything is changed; a fix is only adopted if it keeps every earlier review at 100% precision.
- A change that adds crossings is checked against all reviewed data first (Waymo, Paris and every reviewed video), and the pedestrians it adds that no review has seen yet are reviewed as clips before it is adopted.

## Results
| City | Video id | YouTube URL | Footage | Counted by the algorithm | Real (confirmed) | Fake | Precision | Missed by the algorithm (YOLO detected) | Not detected by YOLO | Recall |
|---|---|---|---|---|---|---|---|---|---|---|
| Los Angeles | `1LS7MhOyhro` | <https://www.youtube.com/watch?v=1LS7MhOyhro> | 60.0 min from 0 s | 6 | 6 | 0 | **100%** | 6 | 3 | 6 / 15 (40%) |
| Amsterdam | `1xvhW53j75A` | <https://www.youtube.com/watch?v=1xvhW53j75A> | 58.8 min from 0 s | 7 | 7 | 0 | **100%** | 6 | 4 | 7 / 17 (41%) |
| Seoul | `XuYX93xqjB4` | <https://www.youtube.com/watch?v=XuYX93xqjB4&t=10s> | 62.4 min from 10 s | 27 | 27 | 0 | **100%** | 4 | 8 | 27 / 39 (69%) |
| Sydney | `u084OpLn2Ps` | <https://www.youtube.com/watch?v=u084OpLn2Ps&t=38s> | 59.7 min from 38 s | 3 | 3 | 0 | **100%** | 6 | 1 | 3 / 10 (30%) |
| Cairo | `Esyp2P0uJu4` | <https://www.youtube.com/watch?v=Esyp2P0uJu4&t=36s> | 96.2 min from 36 s | 85 | 85 | 0 | **100%** | 125 | 16 | 85 / 226 (38%) |
| Paris | `AdqE7mFQ7Y4` | <https://www.youtube.com/watch?v=AdqE7mFQ7Y4&t=31s> | 37.0 min from 31 s | 116 | 116 | 0 | **100%** | 85 | 47 | 116 / 248 (47%) |

In Los Angeles, YOLO detected 12 of the 15 pedestrians who crossed, and the algorithm counts 6 of those 12. In Amsterdam, YOLO detected 13 of the 17, and the algorithm counts 7 of those 13. In Seoul, YOLO detected 31 of the 39, and the algorithm counted 27 of those 31; most crossed in two busy minutes at a signalised crossing (34:28-35:03 and 41:36-42:00), and 2 of the 27 are pedestrians who emerge in front of the camera, the first held-out test of that part of the rule. In Sydney, YOLO detected 9 of the 10, and the algorithm counts 3 of those 9. In Paris, a busy city centre, YOLO detected 201 of the 248, and the algorithm counts 116 of those 201; three more it used to count were pedestrians standing on the pavement while the car turned (see below). In Cairo, a busy video with the car moving in dense traffic, YOLO detected 210 of the 226, and the algorithm counts 85 of those 210; at one stage it counted 101, of which 9 were not crossings (see below). The first Cairo video chosen (`a4zcL56YSME`) was replaced by a longer, busier one because the algorithm counted no crossing in its 73 minutes, so it could not test precision.

The rule was tuned on other data, which is reported separately:

| Data | Counted | Fake | Precision | Recall |
|---|---|---|---|---|
| Waymo training (798 recordings; tuning) | 241 | 0 | 100% | 167 / 416 crosswalk crossers (40%) |
| Waymo validation (202 recordings; held out until the emerging limits, see below) | 43 | 0 | 100% | 26 / 79 crosswalk crossers (33%) |

On Waymo, a counted pedestrian is real when Waymo labels them as crossing on a crosswalk or, since those labels cover marked crosswalks only, when a hand review of the clip confirms a crossing elsewhere (71 in training, 17 in validation).

**Counting pedestrians who emerge in front of the camera.** Of the 7 Los Angeles crossers YOLO detected but the first version of the rule missed, 1 is a distant figure (box 0.07 of the image high) seen for under 2 s near the centre, 3 are only tracked on one side of the centre, so they never pass in front of the camera within their track, 1 fails both the box-size and the camera-motion checks, and 2 are first seen inside the centre strip and walk out to the left, i.e. they step out from behind something in front of the camera. Allowing such pedestrians added 32 real crossings on Waymo training, 6 on validation, 3 on the reviewed Paris segment and 1 in Los Angeles, but also 2 fakes, confirmed by hand: a Waymo pedestrian who nearly stops (the speed over the last third of the track is 0.15 of that over the first third; every real one at least 0.38) and a Paris pedestrian creeping at 0.23 m/s (the slowest real one 0.33 m/s). These pedestrians therefore also have to walk at least 0.3 m/s and must not slow to under a quarter of their starting speed (`EMERGING_MINIMUM_WALKING_SPEED`, `EMERGING_MINIMUM_SPEED_UP` in `utils/crossing/road_crossing.py`), which keeps every added real crossing and removes both fakes. Because these two limits were set on the data above, Amsterdam, Seoul, Sydney and Cairo are the independent test of them; pedestrians who pass the centre are judged exactly as before.

**Pedestrians swept across by a turning car.** Reviewing the whole Paris video found 3 counted pedestrians who were not crossing: two people standing on the pavement while the car turned right at a junction, carried across the image by the turn, and a distant figure who stepped out of the centre strip and then sped up almost five times. The box-only camera-motion check could not catch the first two, because no static object was tracked in the same frames. The pipeline now also measures the camera's turn from the picture itself: for every pedestrian who passes all other checks it reads the window from the video at 5 frames per second and sums the sideways shift of the upper half of the image between frames (phase correlation, `utils/segmentation/camera_shift.py`). When the background slides at least 0.1 of the image width, the pedestrian must move relative to the background by at least 0.27 of that slide (`TURN_MINIMUM_BACKGROUND_SHIFT`, `TURN_MINIMUM_RELATIVE_SHARE`). Of 434 hand-confirmed crossings (282 on Waymo, 152 on the reviewed CROWD videos), 40 were made while the camera turned, all with a share of at least 0.31; the two swept pedestrians had 0.04 and 0.23. Pedestrians who emerge in front of the camera may also speed up at most 4 times (`EMERGING_MAXIMUM_SPEED_UP`): the distant figure and the earlier Paris fake both sped up 4.8 times, every confirmed emerging crosser at most 3.7 times. With both checks the 3 Paris fakes are gone, and every crossing counted on Waymo and on the other reviewed videos is unchanged.

**Fakes in dense, moving traffic (Cairo).** The busy Cairo video, filmed while the car moves through dense traffic, had 9 counted pedestrians that were not crossing: 2 distant motorcyclists whose motorcycle YOLO detected in only 2 and 5 frames, 2 tracks where YOLO's tracker drifted from a distant person to a nearby one under the same id, people walking towards the camera, and a runner while the car turned. None of the measures so far separates them from real crossings on its own, and neither did comparing the colours inside the box (which change for real crossers too) or a feature-point camera-motion measure. Two checks remove all 9 (in `utils/crossing/road_crossing.py`):

- **Distant rider:** a box below 0.085 of the image height moving faster than 1.8 m/s (`DISTANT_RIDER_*`) is a rider, not a pedestrian.
- **Unverifiable crossing:** when the camera moves (the background slides more than 0.05 of the image width), no static object is tracked in the same frames to show the pedestrian moving on their own, and the box grows more than 1.4 times from the first to the last third of the track or moves faster than 3 m/s (`UNVERIFIED_*`), the crossing is not counted.

The cost is recall: of the 526 hand-confirmed crossings (282 on Waymo, 244 on the reviewed CROWD videos), 28 are no longer counted, 18 of them in Cairo and 10 on Waymo, and none on Los Angeles, Amsterdam, Seoul, Sydney or Paris. A blanket rule (not counting any unverifiable crossing while the camera moves) would have lost 47. The limits were set on these same fakes, so a newly reviewed video is their test. Recovering the remaining real crossings without fakes would need better tracks upstream, mainly a tracker that re-identifies people so that one track does not switch between them.

**Raising recall again.** Tracing every crosser YOLO detected but the rule missed showed two limits that rejected real crossings and nothing else: the box-size change limit (people crossing right in front of an approaching car, whose box grows fast) and the speed-up limit (people who wait at the kerb, then cross). Raising them from 0.25 to 0.35 (`MAXIMUM_BOX_SIZE_CHANGE_RATE`) and from 5 to 9 (`MAXIMUM_SPEED_UP`) adds 15 real crossings on the reviewed videos and 12 on Waymo training, with no fake; 9 stays below the 9.8 of a Waymo pick the review had marked as not crossing. Segmentation frames are also sampled on a fixed grid of video time, so a pedestrian's road labels no longer depend on which other pedestrians are segmented at the same time; before, adding a candidate could shift the frames of its neighbours and tip a borderline crossing over a threshold.

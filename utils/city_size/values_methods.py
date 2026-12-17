"""The settings and counts of the methods: each is read from the code that uses it, a stored table, or the hand reviews
in reviews.json; none is typed here."""
import json
import re

from tools.speed_estimation_harness import CALIBRATION_MATCH_SETTINGS
from utils.city_size.measures import (DRIVE_LIMIT_HOURS, HIGHER_MINIMUM_TRACKS, LOWER_MINIMUM_TRACKS, MINIMUM_TRACKS,
                                      SPLIT_HALVES)
from utils.city_size.regression import DETECTABLE
from utils.city_size.sources import ROOT
from utils.crossing import companions, metrics, road_crossing
from utils.lidar import settings as lidar
from utils.reference.urban_centres import NEAREST_KM
from utils.step_frequency import definitions, spectrum, tracks


def add_method_values(src, values, R, R2, cal):
    """Add the values; R, R2: main and robustness results; cal: the conversion constants."""

    def add(name, value, nd, desc, source, unit=""):
        values.add(name, value, nd, unit, desc, source)

    def review(name, key, desc):
        add(name, reviews[key]["value"], 0, desc, f"recorded by hand review: {src.label('reviews.json')}")

    reviews = src.json("reviews.json")
    config = json.loads((ROOT / "default.config").read_text())
    speed_model = src.json("lidar/speed_model_settings.json")
    model_source = src.label("lidar/speed_model_settings.json")

    # ---------------------------------------------------------------- data and selection
    values.topic = "Data and selection of footage"
    add("mMappingLocalities", src.csv("localities/mapping.csv.gz", usecols=["id"]).id.nunique(), 0,
        "localities in the mapping", src.label("localities/mapping.csv.gz"))
    review("mSelHours", "selection_hours", "hours per locality at most in the selection")
    assert reviews["selection_hours"]["value"] == R2["data"]["cap_hours"], "recorded and configured limit differ"
    sel = src.json("footage/localities_without_segments.json")
    assert sel["with_segments"] == R2["data"]["localities"] and sel["indexed"] == R2["data"]["localities_indexed"]
    assert (reviews["localities_other_vehicles"]["value"] + reviews["localities_no_detection_file"]["value"]
            == len(sel["without"]) == sel["indexed"] - sel["with_segments"])
    review("mSelOtherVehicles", "localities_other_vehicles", "indexed localities filmed only from other vehicle types")
    review("mSelNoFile", "localities_no_detection_file", "indexed car-only localities without a detection file")
    left_out = "footage/segments_left_out.txt"
    n_lo = sum(1 for line in src.path(left_out).read_text().splitlines() if line.strip())
    assert n_lo == reviews["segments_left_out"]["value"]
    add("mLeftOutSegments", n_lo, 0, "segments left out because processing failed", src.label(left_out))
    review("mCandidateSegments", "candidate_segments", "segments with crossing candidates")
    add("mDriveLimitH", DRIVE_LIMIT_HOURS, 1, "drive limit (h)", "utils/city_size/measures.py")

    # ---------------------------------------------------------------- detection, tracking, crossing rule
    values.topic = "Settings of detection and of the crossing rule"
    add("mMinConfidence", config["min_confidence"], 2, "detection confidence kept (at least)",
        "default.config min_confidence")
    add("mMinTrackS", road_crossing.MINIMUM_TRACK_SECONDS, 1, "shortest track kept (s)",
        "utils/crossing/road_crossing.py MINIMUM_TRACK_SECONDS")
    add("mImgSize", speed_model["detector_image_size"], 0, "detector image size (lidar datasets)", model_source)
    cp = speed_model["crossing_parameters"]
    add("mBandLeft", cp["boundary_left"], 2, "central band, left edge (normalised x)", model_source)
    add("mBandRight", cp["boundary_right"], 2, "central band, right edge (normalised x)", model_source)
    add("mMinXRange", cp["min_crossing_x_range"], 2, "minimum lateral range (image width), also on the carriageway",
        model_source)
    RC = "utils/crossing/road_crossing.py"
    add("mMaxBoxSizeRate", road_crossing.MAXIMUM_BOX_SIZE_CHANGE_RATE, 2, "largest box-height change rate", RC)
    add("mSegCoarseHz", config["segmentation_coarse_hz"], 0, "segmentation sampling along the track (Hz)",
        "default.config segmentation_coarse_hz")
    add("mSegRefineHz", config["segmentation_refine_hz"], 0, "segmentation sampling around surface changes (Hz)",
        "default.config segmentation_refine_hz")
    add("mMinRoadShare", road_crossing.MINIMUM_ROAD_SHARE, 1, "minimum share of samples on the carriageway", RC)
    add("mMinWalkSpeed", road_crossing.MINIMUM_WALKING_SPEED, 1, "minimum median walking speed (m/s, rule only)", RC)
    add("mMaxWalkSpeed", road_crossing.MAXIMUM_WALKING_SPEED, 1, "maximum median walking speed (m/s, rule only)", RC)
    add("mRuleStature", road_crossing.STATURE_METRES, 1, "stature assumed by the rule (m)", RC)
    add("mMaxSpeedUp", road_crossing.MAXIMUM_SPEED_UP, 0, "largest speed-up over the track", RC)
    add("mTurnBgShift", road_crossing.TURN_MINIMUM_BACKGROUND_SHIFT, 2,
        "background shift that triggers the relative-motion check", RC)
    add("mTurnRelShare", road_crossing.TURN_MINIMUM_RELATIVE_SHARE, 2, "minimum motion relative to the background", RC)
    review("mReviewVideos", "reviewed_videos", "fully reviewed CROWD videos")
    review("mReviewCounted", "reviewed_counted", "crossings counted by the rule in them")
    add("mReviewPrecisionPct", 100 * reviews["reviewed_real"]["value"] / reviews["reviewed_counted"]["value"], 0,
        "precision of the rule on them (%)", f"recorded by hand review: {src.label('reviews.json')}")
    add("mFootpathMinS", tracks.MINIMUM_SECONDS, 0,
        "footpath tracks: minimum duration (s)", "utils/step_frequency/tracks.py")

    # ---------------------------------------------------------------- speed model and gates
    values.topic = "Settings of the speed model and of the lidar tests"
    add("mModelInputs", len(speed_model["feature_names"]), 0, "model inputs", model_source)
    add("mModelTrees", speed_model["extra_trees_n_estimators"], 0, "trees of the ensemble", model_source)
    add("mVarExpansion", speed_model["variance_expansion_factor"], 2, "widening factor of predictions", model_source)
    add("mVarCap", speed_model["variance_correction_cap_mps"], 2, "cap of the widening (m/s)", model_source)
    add("mWaymoTrainSeq", speed_model["training_sequences"], 0, "Waymo training sequences", model_source)
    add("mModelDevTracks", speed_model["development_tracks"], 0, "model development tracks", model_source)
    add("mModelDevRec", speed_model["development_sources"], 0, "recordings of those", model_source)
    add("mModelTestTracks", speed_model["test_tracks"], 0,
        "eligible tracks of the untouched validation split", model_source)
    MET = "utils/crossing/metrics.py"
    assert speed_model["reliability_gates"] == metrics.RELIABILITY_GATES
    add("mGateMinS", metrics.RELIABILITY_GATES["minimum_duration_seconds"], 0, "reliability gate: minimum track (s)",
        MET)
    add("mGateRsq", metrics.RELIABILITY_GATES["minimum_x_fit_r2"], 1, "reliability gate: R^2 of lateral line fit",
        MET)
    add("mGateSceneRefs", metrics.BASE_GATES["minimum_scene_motion_support"], 0,
        "base gate: static scene references", MET)
    settings = "utils/lidar/settings.py"
    add("mBinLow", lidar.SPEED_BINS[0], 1, "average derivative: first bin boundary (m/s)", settings)
    add("mBinHigh", lidar.SPEED_BINS[1], 1, "average derivative: second bin boundary (m/s)", settings)
    add("mBootN", lidar.BOOTSTRAP, 0, "bootstrap resamples (calibration)", settings)
    add("mMatchIoU", CALIBRATION_MATCH_SETTINGS["minimum_mean_iou"], 2, "minimum mean IoU for association",
        "tools/speed_estimation_harness.py")
    add("mStatureLo", lidar.STATURE_FACTORS[0], 2, "stature perturbation, lower factor", settings)
    add("mStatureHi", lidar.STATURE_FACTORS[1], 2, "stature perturbation, upper factor", settings)
    add("mAvTwoMinS", lidar.MINIMUM_SECONDS_IN_VIEW, 0, "Argoverse 2: pedestrian in view at least (s)", settings)
    add("mAvTwoHz", lidar.VIDEO_HZ, 0, "Argoverse 2 video rate (Hz)", settings)
    add("mAvTwoHalfS", lidar.HALF_WINDOW_SECONDS, 1, "half window of the central difference (s)", settings)
    add("mAvTwoFastHz", lidar.ALL_IMAGES_HZ, 0, "Argoverse 2 rerun rate (Hz)", settings)

    # ---------------------------------------------------------------- step frequency
    box = "utils/step_frequency/spectrum.py"
    values.topic = "Settings of step frequency"
    add("mSfMinRows", spectrum.MINIMUM_ROWS, 0, "step frequency: minimum rows", box)
    add("mSfDetrendS", spectrum.DETREND_SECONDS, 1, "detrending window (s)", box)
    add("mSfFmin", spectrum.LOWEST_HZ, 1, "lowest spectrum frequency (Hz)", box)
    add("mSfFmax", spectrum.HIGHEST_HZ, 1, "highest spectrum frequency (Hz)", box)
    add("mSfFmaxShare", spectrum.HIGHEST_RATE_SHARE, 2, "highest frequency as share of the frame rate", box)
    add("mSfBandLo", spectrum.STEP_BAND[0], 1, "step band, lower (Hz)", box)
    add("mSfBandHi", spectrum.STEP_BAND[1], 1, "step band, upper (Hz)", box)
    add("mSfOctave", spectrum.OCTAVE_SHARE, 1, "octave rule: power share of the half", box)
    null, null_source = src.json("step_frequency/null_thresholds.json"), src.label(
        "step_frequency/null_thresholds.json")
    quantile = f"{definitions.NULL_QUANTILE}".replace("0.", "q")
    chosen, strict = definitions.DEFINITIONS["v2"], definitions.DEFINITIONS["strict"]
    assert abs(chosen["quality"] - round(null[quantile], 2)) < 1e-9
    assert definitions.DEFINITIONS["v1"]["quality"] == null["v1_Q"]
    add("mSfQ", null[quantile], 2, "validity threshold q (99.9th percentile of synthetic nulls)", null_source)
    rules = "utils/step_frequency/definitions.py"
    digits = quantile[1:]
    add("mSfQNullPct", 100 * (1 - int(digits) / 10 ** len(digits)), 1,
        "share of simulated tracks without gait above q (%)", rules)
    add("mSfMargin", definitions.band_margin("v2"), 2, "v2: margin inside the band (Hz)", rules)
    add("mSfMinDur", chosen["seconds"], 0, "v2: minimum duration (s)", rules)
    add("mSfMinH", chosen["height"], 2, "v2: minimum median box height", rules)
    add("mStrictMargin", definitions.band_margin("strict"), 2, "strict: margin (Hz)", rules)
    add("mStrictDom", strict["dominance"], 1, "strict: peak dominance", rules)
    add("mStrictDur", strict["seconds"], 0, "strict: minimum duration (s)", rules)
    add("mStrictH", strict["height"], 2, "strict: minimum box height", rules)
    add("mRiderOverlapPct", 100 * tracks.RIDER_OVERLAP, 0, "rider rule: overlap of the smaller box (%)",
        "utils/step_frequency/tracks.py")
    add("mRiderShare", definitions.RIDER_SHARE, 1, "rider rule: share of frames", rules)
    add("mCritSynthPct", 100 * definitions.LARGEST_SYNTHETIC_ERROR, 0,
        "criterion: synthetic median error at most (%)", rules)
    add("mCritRho", definitions.LOWEST_LIDAR_RANK_CORRELATION, 2, "criterion: Waymo Spearman at least", rules)
    add("mCritVehPct", 100 * definitions.LARGEST_VEHICLE_SHARE, 0, "criterion: vehicles valid at most (%)", rules)
    ca = src.csv("step_frequency/candidates.csv")
    v1row = ca[(ca.q.round(2) == round(null["v1_Q"], 2)) & (ca.m == 0.0) & (ca.octave == "v1") & (ca.dom == 1.0) &
               (ca.dur == 3.0) & (ca.h == 0.08)]
    assert len(v1row) == 1
    add("mVOneVehMaxPct", 100 * float(v1row.iloc[0].fv_max), 1, "first definition: largest vehicle valid share (%)",
        src.label("step_frequency/candidates.csv"))

    # ---------------------------------------------------------------- companion, populations, thresholds
    pair = "utils/crossing/companions.py"
    cv = companions.VARIANTS["primary"]
    values.topic = "Settings of companions, populations and thresholds"
    add("mCompNearPct", 100 * cv[0], 0, "companion: near in at least (% of frames)", pair)
    add("mCompDist", cv[1], 1, "companion: centre distance at most (box heights)", pair)
    add("mCompHRatio", cv[2], 2, "companion: height ratio within", pair)
    add("mGhslNearestKm", NEAREST_KM, 0,
        "GHSL match: nearest centre within (km)", "utils/reference/urban_centres.py")
    limits = "utils/city_size/measures.py"
    add("mThrMain", MINIMUM_TRACKS, 0, "localities enter with at least (tracks)", limits)
    add("mThrLow", LOWER_MINIMUM_TRACKS, 0, "lower threshold (tracks)", limits)
    add("mThrHigh", HIGHER_MINIMUM_TRACKS, 0, "higher threshold (tracks)", limits)
    review("mGhslRulePct", "ghsl_match_rule_pct",
           "rule: GHSL primary if at least this share of speed localities matched (%)")
    add("mGhslMatchedPct", 100 * R["P_speed"]["localities_ghsl"] / R["P_speed"]["localities_50"], 1,
        "speed localities (>= 50) matched to a GHSL centre (%)", "calculated in utils/city_size/main_results.py")
    add("mDraws", cal["draws"], 0, "draws of slope and constant",
        "calculated in utils/lidar/conversion.py")
    add("mClassicIntercept", R["literature"]["classic_intercept_fts"], 2, "classic relation intercept (ft/s)",
        "calculated in utils/city_size/main_results.py")
    add("mMdeFactor", DETECTABLE, 2, "factor of the detectable slope (80 % power)", "utils/city_size/regression.py")
    add("mSplitHalfN", SPLIT_HALVES, 0, "random split halves", limits)
    P = src.csv("crossings/reliable_crossings.csv.gz", usecols=["video", "segment", "drive_hours"],
                dtype={"video": str})
    P = P[~(P.drive_hours > DRIVE_LIMIT_HOURS)]
    add("mOneSegmentVideosPct", 100 * float((P.groupby("video").segment.nunique() == 1).mean()), 1,
        "videos of the speed set (after the drive limit) with one segment (%)",
        src.label("crossings/reliable_crossings.csv.gz"))
    add("mSfOwnThrCross", definitions.LOCALITY_THRESHOLDS["primary"]["crossers"], 0,
        "analysis of step frequency by itself: crossers per locality", rules)
    add("mSfOwnThrFoot", definitions.LOCALITY_THRESHOLDS["primary"]["other"], 0,
        "analysis of step frequency by itself: footpath tracks per locality", rules)
    # size of the perturbation behind the common-shift constant. The calibration's response keys are named by
    # the factors (E_c_0.95_1.05), which must be among the factors of the test and symmetric.
    _src = cal["common_shift"]["elasticity_common"]["source"]
    _lo, _hi = (float(x) for x in re.search(r"E_c_([\d.]+)_([\d.]+)", _src).groups())
    assert {_lo, _hi} <= set(lidar.SHIFT_FACTORS), (_lo, _hi)
    assert abs((1 - _lo) - (_hi - 1)) < 1e-12, (_lo, _hi)
    add("mPerturbPct", 100 * (_hi - 1), 0, "perturbation of the common-shift measurement: every track's "
        "lateral motion " "x(1 -+ this %)", settings)

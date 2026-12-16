"""The numbers of the Methods as macros, each read from where it is set: a constant of the code (read with ast, not
imported), a key of a json/csv file, or a count. Facts about the selection and the manual review that no table holds
are
in recorded.py. Appends to numbers.tex / numbers.csv after numbers_robustness.py (rerun-safe: drops its own macros)."""
import ast
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, OUTPUT, find  # noqa: E402
import recorded as REC  # noqa: E402
from shared import SP, SP_SRC  # noqa: E402

BUILD = OUTPUT
ME = "build/numbers_methods.py"
OLD = pd.read_csv(BUILD / "numbers.csv", keep_default_na=False)
OLD = OLD[OLD.script != ME]
MAC = []


def tex(s):
    return "\\ensuremath{" + s.replace("-", "{-}").replace(" ", "\\ ") + "}"


def add(name, value, nd, desc, source, unit=""):
    assert name.isalpha(), name
    s = f"{int(round(value)):,}".replace(",", "{,}") if nd == 0 else f"{value:.{nd}f}"
    MAC.append({"macro": "\\" + name, "value": value, "formatted": s, "unit": unit, "description": desc,
                "source": source, "script": ME})


def const(rel, name, key=None):
    """Module-level constant of a Python file (literal), read with ast."""
    tree = ast.parse(find(rel).read_text())
    for n in tree.body:
        tgt = n.targets[0] if isinstance(n, ast.Assign) else (n.target if isinstance(n, ast.AnnAssign) else None)
        if isinstance(tgt, ast.Name) and tgt.id == name:
            v = ast.literal_eval(n.value)
            return v[key] if key is not None else v
        if isinstance(tgt, ast.Tuple) and name in [e.id for e in tgt.elts if isinstance(e, ast.Name)]:
            return ast.literal_eval(n.value)[[e.id for e in tgt.elts].index(name)]
    raise KeyError(f"{rel}: {name}")


def code(rel):
    """Text of a script with every gap reduced to one space, so that line breaks do not matter to a pattern."""
    return re.sub(r"\s+", " ", re.sub(r"(?<=[(\[{])\s+", "", find(rel).read_text()))


def rx(rel, pat, group=1, cast=float):
    """Value from a regular expression that must match in the file, every match giving the same value."""
    m = {x.group(group) for x in re.finditer(pat, code(rel))}
    assert len(m) == 1, (rel, pat, m)
    return cast(m.pop().replace(",", ""))


def js(rel, *keys):
    d = json.load(open(find(rel)))
    for k in keys:
        d = d[k]
    return d


R = json.load(open(BUILD / "results_main.json"))
R2 = json.load(open(BUILD / "results_robustness.json"))
N = OLD.set_index("macro")

# ---------------------------------------------------------------- data and selection
MP = "inputs/localities/mapping.csv"
add("mMappingLocalities", pd.read_csv(find(MP), usecols=["id"]).id.nunique(), 0, "localities in the mapping", MP)
add("mSelHours", REC.SELECTION_HOURS, 0, "hours per locality at most in the selection", "build/recorded.py")
assert MAC[-1]["value"] == R2["data"]["cap_hours"], "recorded and configured cap differ"
sel = js("inputs/footage/localities_without_segments.json")
assert sel["with_segments"] == R2["data"]["localities"] and sel["indexed"] == R2["data"]["localities_indexed"]
n_veh, n_nofile = REC.LOCALITIES_OTHER_VEHICLES, REC.LOCALITIES_NO_DETECTION_FILE
assert n_veh + n_nofile == len(sel["without"]) == sel["indexed"] - sel["with_segments"]
add("mSelOtherVehicles", n_veh, 0, "indexed localities filmed only from other vehicle types", "build/recorded.py")
add("mSelNoFile", n_nofile, 0, "indexed car-only localities without a detection file", "build/recorded.py")
LO = "inputs/footage/segments_left_out.txt"
n_lo = sum(1 for ln in open(find(LO)) if ln.strip())
assert n_lo == REC.SEGMENTS_LEFT_OUT
add("mLeftOutSegments", n_lo, 0, "segments left out because processing failed", LO)
add("mCandidateSegments", REC.CANDIDATE_SEGMENTS, 0, "segments with crossing candidates", "build/recorded.py")
add("mDriveLimitH", const("build/shared.py", "LIMIT"), 1, "drive limit (h)",
    "build/shared.py LIMIT")

# ---------------------------------------------------------------- detection, tracking, crossing rule
CFG = json.load(open(find("default.config")))
add("mMinConfidence", CFG["min_confidence"], 2, "detection confidence kept (at least)",
    "default.config min_confidence")
add("mMinTrackS", const("utils/crossing/road_crossing.py", "MINIMUM_TRACK_SECONDS"), 1, "shortest track kept (s)",
    "utils/crossing/road_crossing.py MINIMUM_TRACK_SECONDS")
TS = "inputs/lidar/waymo/tracking_settings.json"
add("mImgSize", js(TS, "tracking", "yolo_imgsz"), 0, "detector image size (lidar datasets)", TS)
CR = "inputs/lidar/waymo/crossing_calibration_report.json"
cp = js(CR, "crossing_parameters")
add("mBandLeft", cp["boundary_left"], 2, "central band, left edge (normalised x)", CR)
add("mBandRight", cp["boundary_right"], 2, "central band, right edge (normalised x)", CR)
add("mMinXRange", cp["min_crossing_x_range"], 2, "minimum lateral range (image width), also on the carriageway", CR)
RC = "utils/crossing/road_crossing.py"
add("mMaxBoxSizeRate", const(RC, "MAXIMUM_BOX_SIZE_CHANGE_RATE"), 2, "largest box-height change rate", RC)
add("mSegCoarseHz", CFG["segmentation_coarse_hz"], 0, "segmentation sampling along the track (Hz)",
    "default.config segmentation_coarse_hz")
add("mSegRefineHz", CFG["segmentation_refine_hz"], 0, "segmentation sampling around surface changes (Hz)",
    "default.config segmentation_refine_hz")
add("mMinRoadShare", const(RC, "MINIMUM_ROAD_SHARE"), 1, "minimum share of samples on the carriageway", RC)
add("mMinWalkSpeed", const(RC, "MINIMUM_WALKING_SPEED"), 1, "minimum median walking speed (m/s, rule only)", RC)
add("mMaxWalkSpeed", const(RC, "MAXIMUM_WALKING_SPEED"), 1, "maximum median walking speed (m/s, rule only)", RC)
add("mRuleStature", const(RC, "STATURE_METRES"), 1, "stature assumed by the rule (m)", RC)
add("mMaxSpeedUp", const(RC, "MAXIMUM_SPEED_UP"), 0, "largest speed-up over the track", RC)
add("mTurnBgShift", const(RC, "TURN_MINIMUM_BACKGROUND_SHIFT"), 2,
    "background shift that triggers the relative-motion check", RC)
add("mTurnRelShare", const(RC, "TURN_MINIMUM_RELATIVE_SHARE"), 2, "minimum motion relative to the background", RC)
n_cnt, n_real = REC.REVIEWED_COUNTED, REC.REVIEWED_REAL
add("mReviewVideos", REC.REVIEWED_VIDEOS, 0, "fully reviewed CROWD videos", "build/recorded.py")
add("mReviewCounted", n_cnt, 0, "crossings counted by the rule in them", "build/recorded.py")
add("mReviewPrecisionPct", 100 * n_real / n_cnt, 0, "precision of the rule on them (%)", "build/recorded.py")
add("mFootpathMinS", const("upstream/step_frequency/first_pass.py", "MIN_S"), 0,
    "footpath tracks: minimum duration (s)", "upstream/step_frequency/first_pass.py MIN_S")

# ---------------------------------------------------------------- speed model and gates
PMJ = "inputs/lidar/waymo/production_model.json"
pm = json.load(open(find(PMJ)))
add("mModelInputs", len(pm["feature_names"]), 0, "model inputs", PMJ)
add("mModelTrees", pm["extra_trees_n_estimators"], 0, "trees of the ensemble", PMJ)
add("mVarExpansion", pm["variance_expansion_factor"], 2, "widening factor of predictions", PMJ)
add("mVarCap", pm["variance_correction_cap_mps"], 2, "cap of the widening (m/s)", PMJ)
PIPE = "inputs/lidar/waymo/crowd_waymo_pipeline_model.json"
add("mWaymoTrainSeq", js(CR, "training_sequences"), 0, "Waymo training sequences", CR)
add("mModelDevTracks", pm["development_tracks"], 0, "model development tracks", PMJ)
add("mModelDevRec", pm["development_sources"], 0, "recordings of those", PMJ)
add("mModelTestTracks", pm["external_test_metrics"]["all_model_eligible_metrics"]["count"], 0,
    "eligible tracks of the untouched validation split", PMJ + " external_test_metrics")
MET = "utils/crossing/metrics.py"
assert pm["reliability_gates"] == const(MET, "RELIABILITY_GATES")
add("mGateMinS", const(MET, "RELIABILITY_GATES", "minimum_duration_seconds"), 0, "reliability gate: minimum track (s)",
    MET)
add("mGateRsq", const(MET, "RELIABILITY_GATES", "minimum_x_fit_r2"), 1, "reliability gate: R^2 of lateral line fit",
    MET)
add("mGateSceneRefs", const(MET, "BASE_GATES", "minimum_scene_motion_support"), 0,
    "base gate: static scene references", MET)
AVT = "upstream/lidar/av2_tests.py"
e1 = rx(AVT, r"def ad_binned\(x, y, edges=\(([\d.]+), ([\d.]+)\)\):", 1)
e2 = rx(AVT, r"def ad_binned\(x, y, edges=\(([\d.]+), ([\d.]+)\)\):", 2)
add("mBinLow", e1, 1, "average derivative: first bin boundary (m/s)", AVT)
add("mBinHigh", e2, 1, "average derivative: second bin boundary (m/s)", AVT)
WCS = "upstream/lidar/waymo_calibration.py"
add("mBootN", const(WCS, "B"), 0, "bootstrap resamples (calibration)", WCS)
add("mMatchIoU", const("tools/speed_estimation_harness.py", "CALIBRATION_MATCH_SETTINGS", "minimum_mean_iou"), 2,
    "minimum mean IoU for association", "speed_estimation_harness.py CALIBRATION_MATCH_SETTINGS")
add("mStatureLo", rx(WCS, r"for k in \(([\d.]+), ([\d.]+)\):", 1), 2, "stature perturbation, lower factor", WCS)
add("mStatureHi", rx(WCS, r"for k in \(([\d.]+), ([\d.]+)\):", 2), 2, "stature perturbation, upper factor", WCS)

# ---------------------------------------------------------------- Argoverse 2
LID = "upstream/lidar/"
add("mAvTwoMinS", rx(LID + "av2_list.py", r"\(span >= ([\d.]+)\)"), 0, "Argoverse 2: pedestrian in view at least (s)",
    LID + "av2_list.py")
add("mAvTwoHz", rx(LID + "av2_chain.py", r"nearest each annotated sweep \((\d+) Hz\)"), 0,
    "Argoverse 2 video rate (Hz)", LID + "av2_chain.py")
add("mAvTwoHalfS", rx(LID + "av2_chain.py", r"t >= t\[k\] - ([\d.]+) - 1e-3"), 1,
    "half window of the central difference (s)", LID + "av2_chain.py")
add("mAvTwoFastHz", rx(LID + "av2_chain.py", r"all front-centre images \((\d+) Hz\)"), 0,
    "Argoverse 2 rerun rate (Hz)", LID + "av2_chain.py")

# ---------------------------------------------------------------- step frequency
CB = "upstream/step_frequency/cadence_box.py"
add("mSfMinRows", rx("upstream/step_frequency/first_pass.py", r"if len\(t\) >= (\d+) else"), 0,
    "step frequency: minimum rows", "upstream/step_frequency/first_pass.py")
add("mSfDetrendS", rx(CB, r"def detrend\(t, x, win=([\d.]+)\)"), 1, "detrending window (s)", CB)
add("mSfFmin", rx(CB, r"freqs = np\.arange\(([\d.]+), fmax"), 1, "lowest spectrum frequency (Hz)", CB)
add("mSfFmax", rx(CB, r"fmax = min\(([\d.]+), ([\d.]+) \* fps\)", 1), 1, "highest spectrum frequency (Hz)", CB)
add("mSfFmaxShare", rx(CB, r"fmax = min\(([\d.]+), ([\d.]+) \* fps\)", 2), 2,
    "highest frequency as share of the frame rate", CB)
add("mSfBandLo", rx(CB, r"band = \(freqs >= ([\d.]+)\) & \(freqs <= ([\d.]+)\)", 1), 1, "step band, lower (Hz)", CB)
add("mSfBandHi", rx(CB, r"band = \(freqs >= ([\d.]+)\) & \(freqs <= ([\d.]+)\)", 2), 1, "step band, upper (Hz)", CB)
add("mSfOctave", rx(CB, r"if P\[j\] >= ([\d.]+) \* P\[i\]"), 1, "octave rule: power share of the half", CB)
QT = "inputs/step_frequency/null_thresholds.json"
V2S = "upstream/step_frequency/tables_by_definition.py"
v2 = re.search(r'"v2": \(fin & \(d\.q_v1 >= ([\d.]+)\) & \(raw >= (\d+)\) & \(raw <= (\d+)\) & \(dom >= ([\d.]+)\) & '
               r'\(d\.dur_s >= ([\d.]+)\) & \(d\.med_h >= ([\d.]+)\)', code(V2S)).groups()
st = re.search(r'"strict": \(fin & \(d\.q_v1 >= ([\d.]+)\) & \(raw >= (\d+)\) & \(raw <= (\d+)\) '
               r'& \(dom >= ([\d.]+)\) & \(d\.dur_s >= ([\d.]+)\) & \(d\.med_h >= ([\d.]+)\)',
               code(V2S)).groups()
assert abs(float(v2[0]) - round(js(QT, "q999"), 2)) < 1e-9
add("mSfQ", js(QT, "q999"), 2, "validity threshold q (99.9th percentile of synthetic nulls)", QT)
QKEY = "q999"                      # the key read above: 99.9th percentile of the null q
add("mSfQNullPct", 100 * (1 - int(QKEY[1:]) / 10 ** len(QKEY[1:])), 1,
    "share of simulated tracks without gait above q (%)", QT + " key q999")
band_lo = rx(CB, r"band = \(freqs >= ([\d.]+)\) & \(freqs <= ([\d.]+)\)", 1)
add("mSfMargin", int(v2[1]) / 100 - band_lo, 2, "v2: margin inside the band (Hz)", V2S)
add("mSfMinDur", float(v2[4]), 0, "v2: minimum duration (s)", V2S)
add("mSfMinH", float(v2[5]), 2, "v2: minimum median box height", V2S)
add("mStrictMargin", int(st[1]) / 100 - band_lo, 2, "strict: margin (Hz)", V2S)
add("mStrictDom", float(st[3]), 1, "strict: peak dominance", V2S)
add("mStrictDur", float(st[4]), 0, "strict: minimum duration (s)", V2S)
add("mStrictH", float(st[5]), 2, "strict: minimum box height", V2S)
FEATURES = "upstream/step_frequency/track_features.py"
ov = re.findall(r"overlap_small\(bx, B\) >= ([\d.]+)", code(FEATURES))
assert len(set(ov)) == 1
add("mRiderOverlapPct", 100 * float(ov[0]), 0, "rider rule: overlap of the smaller box (%)", FEATURES)
add("mRiderShare", rx(V2S, r"rider = d\.rider_share\.fillna\(0\) >= ([\d.]+)"), 1, "rider rule: share of frames", V2S)
VSL = "upstream/step_frequency/candidates_synthetic_lidar.py"
add("mCritSynthPct", 100 * rx(VSL, r"ok = ok and med <= ([\d.]+)"), 0, "criterion: synthetic median error at most (%)",
    VSL)
add("mCritRho", rx(VSL, r"rho >= ([\d.]+)\)\)"), 2, "criterion: Waymo Spearman at least", VSL)
VSS = "upstream/step_frequency/candidates_footage.py"
add("mCritVehPct", 100 * rx(VSS, r'r\[f"fv_\{c\}"\] <= ([\d.]+)'), 0, "criterion: vehicles valid at most (%)", VSS)
ca = pd.read_csv(INPUTS / "step_frequency/candidates.csv")
v1row = ca[(ca.q.round(2) == round(js(QT, "v1_Q"), 2)) & (ca.m == 0.0) & (ca.octave == "v1") & (ca.dom == 1.0) &
           (ca.dur == 3.0) & (ca.h == 0.08)]
assert len(v1row) == 1
add("mVOneVehMaxPct", 100 * float(v1row.iloc[0].fv_max), 1, "first definition: largest vehicle valid share (%)",
    "inputs/step_frequency/candidates.csv")

# ---------------------------------------------------------------- companion, populations, thresholds
COMP = "upstream/companions/companion.py"
cv = const(COMP, "VARIANTS")["primary"]
add("mCompNearPct", 100 * cv[0], 0, "companion: near in at least (% of frames)", COMP)
add("mCompDist", cv[1], 1, "companion: centre distance at most (box heights)", COMP)
add("mCompHRatio", cv[2], 2, "companion: height ratio within", COMP)
add("mGhslNearestKm", rx("upstream/population_income/ghsl_match.py", r"best\[1\] <= ([\d.]+)"), 0,
    "GHSL match: nearest centre within (km)", "upstream/population_income/ghsl_match.py")
CSA = "upstream/city_size/city_size_analysis.py"
thr = rx(CSA, r"for t in \((\d+), (\d+), (\d+)\)\)", 0, str)
t50, t30, t100 = [int(x) for x in re.findall(r"\d+", thr)]
add("mThrMain", t50, 0, "localities enter with at least (tracks)", CSA)
add("mThrLow", t30, 0, "lower threshold (tracks)", CSA)
add("mThrHigh", t100, 0, "higher threshold (tracks)", CSA)
add("mGhslRulePct", REC.GHSL_MATCH_RULE_PCT, 0,
    "rule: GHSL primary if at least this share of speed localities matched (%)", "build/recorded.py")
add("mGhslMatchedPct", 100 * R["P_speed"]["localities_ghsl"] / R["P_speed"]["localities_50"], 1,
    "speed localities (>= 50) matched to a GHSL centre (%)", "output/results_main.json")
add("mDraws", json.load(open(BUILD / "calibration.json"))["draws"], 0, "draws of slope and constant",
    "output/calibration.json")
add("mClassicIntercept", R["literature"]["classic_intercept_fts"], 2, "classic relation intercept (ft/s)",
    "results_main.json literature")
add("mMdeFactor", rx(CSA, r'"mde80": ([\d.]+) \* se'), 2, "factor of the detectable slope (80 % power)", CSA)
add("mSplitHalfN", rx("build/main_results.py", r"for _ in range\((\d+)\): V2 = V2\.assign"), 0,
    "random split halves", "build/main_results.py")
P = pd.read_csv(SP["table"], usecols=["video", "segment", "drive_hours"], dtype={"video": str})
P = P[~(P.drive_hours > const("build/shared.py", "LIMIT"))]
add("mOneSegmentVideosPct", 100 * float((P.groupby("video").segment.nunique() == 1).mean()), 1,
    "videos of the speed set (after the drive limit) with one segment (%)", SP_SRC["table"])
CA9 = "upstream/step_frequency/locality_analysis.py"
add("mSfOwnThrCross", const(CA9, "THR")["primary"]["crossers"], 0, "step frequency's own plan: crossers per locality",
    CA9)
add("mSfOwnThrFoot", const(CA9, "THR")["primary"]["other"], 0,
    "step frequency's own plan: footpath tracks per locality", CA9)
# size of the perturbation behind the common-shift constant. The calibration's response keys are named by
# the factors (lidar.pooled.E_c_0.95_1.05); the factors must be in perturbation.py's PERTURBATIONS and symmetric.
PTB = "upstream/lidar/perturbation.py"
_src = json.load(open(BUILD / "calibration.json"))["common_shift"]["elasticity_common"]["source"]
_lo, _hi = (float(x) for x in re.search(r"E_c_([\d.]+)_([\d.]+)", _src).groups())
_mult = rx(PTB, r'\("mult", f\) for f in \(([\d., ]+)\)', 1, str)
assert {_lo, _hi} <= {float(x) for x in _mult.split()}, (_mult, _lo, _hi)
assert abs((1 - _lo) - (_hi - 1)) < 1e-12, (_lo, _hi)
add("mPerturbPct", 100 * (_hi - 1), 0, "perturbation of the common-shift measurement: every track's lateral motion "
    "x(1 -+ this %)", "output/calibration.json (common_shift.elasticity_common.source) and " + PTB)
NEW = pd.DataFrame(MAC)
ALL = pd.concat([OLD, NEW], ignore_index=True)
assert ALL.macro.is_unique, ALL[ALL.macro.duplicated()].macro.tolist()
with open(BUILD / "numbers.tex", "w") as f:
    f.write("% Generated by build/numbers_main.py, numbers_robustness.py and numbers_methods.py. "
            "Do not edit by hand.\n")
    for r in ALL.itertuples():
        f.write(f"\\newcommand{{{r.macro}}}{{{tex(str(r.formatted))}}}\n")
ALL.to_csv(BUILD / "numbers.csv", index=False)
print(len(OLD), "+", len(NEW), "macros")
print(NEW[["macro", "formatted"]].to_string())

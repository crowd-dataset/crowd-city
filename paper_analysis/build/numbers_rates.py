"""macros of rate_results.py (frame-rate audit fr*, step frequency of confirmed road crossings sfSel*, octave rule
oct*, companion with joined ids compJoined*) appended to numbers.tex / numbers.csv after numbers_methods.py
(rerun-safe: drops its own earlier macros), and the table tables/supp_sf_selected.tex with its note. No value typed."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import OUTPUT  # noqa: E402

BUILD = OUTPUT
R = json.load(open(BUILD / "results_main.json"))
R3 = json.load(open(BUILD / "results_rates.json"))
ME = "build/numbers_rates.py"
SRC = "output/results_rates.json"
OLD = pd.read_csv(BUILD / "numbers.csv", keep_default_na=False)
OLD = OLD[OLD.script != ME]
MAC = []
SP = {"pooled_ghsl": "PooledGhsl", "pooled_map": "PooledMap", "within_ghsl": "WithinGhsl", "within_map": "WithinMap",
      "gdp_ghsl": "GdpGhsl", "gdp_map": "GdpMap"}
SPL = {"pooled_ghsl": "Pooled, GHSL", "pooled_map": "Pooled, mapping", "within_ghsl": "Within country, GHSL",
       "within_map": "Within country, mapping", "gdp_ghsl": "With GDP per head, GHSL",
       "gdp_map": "With GDP per head, mapping"}


def tex(s):
    return "\\ensuremath{" + s.replace("-", "{-}").replace(" ", "\\ ") + "}"


def num(v, nd, sign=False):
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def add(name, value, nd=2, desc="", unit="", sign=False, text=None):
    assert name.isalpha(), name
    s = text if text is not None else ((f"{int(round(value)):+,}" if sign else f"{int(round(value)):,}").replace(",",
                                                                                                                 "{,}")
                                       if nd == 0 else num(value, nd, sign))
    MAC.append({"macro": "\\" + name, "value": value, "formatted": s, "unit": unit, "description": desc, "source": SRC,
                "script": ME})


def add_ci(name, v, lo, hi, nd, desc, unit="", sign=True):
    add(name, v, nd, desc, unit, sign)
    add(name + "Lo", lo, nd, desc + " (95 % CI lower)", unit, sign)
    add(name + "Hi", hi, nd, desc + " (95 % CI upper)", unit, sign)
    add(name + "CI", v, nd, desc + " with 95 % CI", unit, text=f"{num(v, nd, sign)} [{num(lo, nd, sign)}, "
        f"{num(hi, nd, sign)}]")


# ------------------------------------------------------------------ frame rates
m = R3["manifests"]
add("frManifestStems", m["stems"], 0, "label-store manifests read (final pass, one per segment)", "segments")
add("frManifestFractional", m["video_ne_stem_gt_1e-3"], 0, "manifests whose exact rate differs from the file "
    "name's integer", "segments")
NM = {"le011": "Small", "011to1": "Mid", "gt1": "Large", "none": "None"}
for tag, nm in (("reliable_limit", ""), ("reliable_all", "All")):
    f = R3["framerate_speed"][tag]
    add(f"frSpeedTracks{nm}", f["n_tracks"], 0, f"reliable crossings ({tag})", "tracks")
    add(f"frSpeedSegments{nm}", f["n_segment"], 0, f"their segments ({tag})", "segments")
    add(f"frSpeedLocalities{nm}", f["n_loc"], 0, f"their localities ({tag})", "localities")
    for k, c in NM.items():
        add(f"frSpeed{c}Pct{nm}", 100 * f["tracks"][k], 2, f"reliable crossings with rate deviation "
            f"class {k} (%, {tag})", "%")
        add(f"frSpeed{c}N{nm}", f["tracks_n"][k], 0, f"reliable crossings with rate deviation class {k} ({tag})",
            "tracks")
        add(f"frSpeed{c}SegPct{nm}", 100 * f["segment"][k], 2, f"segments, worst class {k} (%, {tag})", "%")
        add(f"frSpeed{c}LocPct{nm}", 100 * f["loc"][k], 1, f"localities with any segment in class {k} (%, {tag})", "%")
        add(f"frSpeed{c}LocN{nm}", f["loc_n"][k], 0, f"localities with any segment in class {k} ({tag})", "localities")
    add(f"frSpeedMaxDevPct{nm}", 100 * f["max_abs_dev"], 0, f"largest |r_stem / r_exact - 1| (%, {tag})", "%")
fs = R3["framerate_speed"]
add("frSpeedLargeCountries", fs["gt1_countries"], 0, "countries with crossings deviating by more than 1 %",
    "countries")
top = next(iter(fs["gt1_by_country"].items()))
add("frSpeedLargeTopShare", 100 * fs["gt1_top_country_share_of_gt1"], 0,
    f"share of the > 1 % crossings in the top country ({top[0]}) (%)", "%")
b = R3["framerate_bias"]
add("frLogRatioLocSd", b["locality_mean_log_ratio_pct"]["sd"], 2, "SD of locality means of 100 ln(r_stem / r_exact)",
    "%")
add("frEcOverKappa", R3["constants"]["E_c_over_kappa"], 2,
    "rate error -> real-unit difference: E_c / common-shift constant")
for k in ("pooled_ghsl", "pooled_map", "within_ghsl", "within_map"):
    x = b[k]
    add_ci(f"frBias{SP[k]}", x["slope_pct_rate"], x["lo"], x["hi"], 3,
           f"slope of locality mean 100 ln(r_stem/r_exact) " f"on log10 pop, {k} (% per tenfold)", "%")
    add_ci(f"frBiasReal{SP[k]}", x["slope_pct_rate_real"], x["lo_real"], x["hi_real"], 3,
           f"implied bias of the real-unit slope, {k} (% per tenfold)", "%")
    add_ci(f"frBiasShare{SP[k]}", 100 * x["slope_pct_rate_share"], 100 * x["lo_share"], 100 * x["hi_share"], 1,
           f"implied bias as a share of the classic relation, {k} (%)", "%")
s = R3["framerate_sens_speed"]
add("frSensDropN", s["no_dev_gt05"]["dropped_tracks"], 0, "crossings of segments deviating by more than "
    "0.5 % (left out)", "tracks")
add("frSensDropPct", 100 * s["no_dev_gt05"]["dropped_share"], 1, "same, % of the crossings after the drive limit", "%")
add("frSensMissingN", s["no_missing"]["dropped_tracks"], 0, "crossings without a manifest rate", "tracks")
for k, x in s["no_dev_gt05"]["rows"].items():
    add_ci(f"frSens{SP[k]}Share", 100 * x["share"], 100 * x["share_lo"], 100 * x["share_hi"], 1,
           f"share of the classic relation without segments deviating > 0.5 %, {k} (%)", "%")
    add(f"frSens{SP[k]}ShareMain", 100 * R["P_speed"]["rows"][k]["share"], 1, f"main share, {k} (%)", "%")
    add(f"frSens{SP[k]}DiffPp", 100 * (x["share"] - R["P_speed"]["rows"][k]["share"]), 2,
        f"change of the share without segments deviating > 0.5 %, {k} (percentage points)", "pp", sign=True)
add("frSensMaxAbsDiffPp", max(abs(100 * (x["share"] - R["P_speed"]["rows"][k]["share"])) for k,
                              x in s["no_dev_gt05"]["rows"].items()), 2,
    "largest change of a main speed share without " "segments deviating > 0.5 % (percentage points)", "pp")
# the speeds recomputed at the exact rate against the speeds at the name's rate
e = R3["framerate_exact"]
add("frExactPicksN", e["picks_recomputed"], 0, "selected crossings recomputed at the exact frame rate (name and "
    "exact rate differ)", "tracks")
add("frExactSegments", e["segments_recomputed"], 0, "their segments", "segments")
add("frExactReliableBefore", e["reliable_before"], 0, "reliable crossings at the name's rate", "tracks")
add("frExactReliable", e["reliable_after"], 0, "reliable crossings at the exact rate", "tracks")
add("frExactGained", e["gained"], 0, "crossings reliable only at the exact rate", "tracks")
add("frExactLost", e["lost"], 0, "crossings reliable only at the name's rate", "tracks")
add("frExactMeanChange", e["mean_change"], 4, "mean change of the speed, crossings reliable at both "
    "rates (exact - name)", "m/s", sign=True)
add("frExactLargeN", e["changed_gt_005"], 0, "crossings whose speed changed by more than 0.05 m/s", "tracks")
add("frExactMaxAbsDiffPp", e["max_abs_share_diff_pp"], 2, "largest change of the share of the classic relation over "
    "the six speed rows (percentage points)", "pp")
for k in e["rows"]["exact"]:
    for s_, nm_ in (("name", "Before"), ("exact", "After")):
        x = e["rows"][s_][k]
        add(f"frExact{SP[k]}Slope{nm_}", x["slope"], 5, f"speed slope per tenfold, {k}, {s_} rate", "m/s", sign=True)
        add_ci(f"frExact{SP[k]}Share{nm_}", 100 * x["share"], 100 * x["share_lo"], 100 * x["share_hi"], 1,
               f"share of the classic relation, {k}, {s_} rate (%)", "%")
sf = R3["framerate_sf"]
add("frSfValid", sf["valid"], 0, "valid step-frequency readings", "readings")
add("frSfStemRateN", sf["rate_source_stem_valid"], 0, "valid readings timed with the file name's integer "
    "rate (no manifest)", "readings")
add("frSfStemRatePct", 100 * sf["rate_source_stem_valid"] / sf["valid"], 1, "same (%)", "%")
add("frSfStemRateStems", sf["rate_source_stem_stems"], 0, "their segments", "segments")
add("frSfStemRateCrossers", sf["rate_source_stem_crossers"], 0, "of those readings, crossers", "readings")
fb = sf["classes_fallback_stems"]
add("frSfStemRateKnownN", fb["n_tracks"] - fb["tracks_n"]["none"], 0,
    "of those, readings whose exact rate is now known (later manifests)", "readings")
add("frSfStemRateKnownMaxDevPct", 100 * fb["max_abs_dev"], 2, "largest deviation among those (%)", "%")
for M, nm in (("sf_v2_crossers", "Cross"), ("sf_v2_footpath", "Foot")):
    x = R3["framerate_sens_sf"][M]
    add(f"frSf{nm}DropN", x["dropped_tracks"], 0, f"{M}: readings timed with the integer rate, after the drive limit",
        "readings")
    for k, r in x["rows"].items():
        add_ci(f"frSf{nm}{SP[k]}Pct", r["pct"], r["pct_lo"], r["pct_hi"], 2, f"{M} without integer-rate readings, {k} "
               f"(% per tenfold)", "%")
    add(f"frSf{nm}MaxAbsDiffPct", max(abs(r["pct"] - R[M]["rows"][k]["pct"]) for k, r in x["rows"].items()), 2,
        f"{M}: largest change of a main row without integer-rate readings (% per tenfold)", "%")

# ------------------------------------------------------------------ confirmed road crossings
c = R3["sf_composition"]
for tag, nm in (("all", ""), ("loc50", "Loc")):
    x = c[tag]
    add(f"sfSelCrossers{nm}", x["crossers"], 0, f"valid crosser readings after the drive limit ({tag})", "readings")
    add(f"sfSelConfirmed{nm}", x["selected"], 0, f"of those, confirmed road crossings ({tag})", "readings")
    add(f"sfSelDetectorOnly{nm}", x["detector_only"], 0, f"of those, picks of the original detector only ({tag})",
        "readings")
    add(f"sfSelConfirmedPct{nm}", 100 * x["selected_share"], 1, f"confirmed share ({tag}, %)", "%")
add("sfSelConfirmedBefore", c["before_limit"]["selected"], 0, "confirmed road crossings among valid crosser "
    "readings, before the drive limit", "readings")
add("sfSelCrossersBefore", c["before_limit"]["crossers"], 0, "valid crosser readings, before the drive limit",
    "readings")
add("sfSelPartsR", c["parts_both50_r"], 2, "r of locality means, confirmed vs detector-only (both >= 50)")
add("sfSelPartsN", c["parts_both50_n"], 0, "localities of that r", "localities")
S = R3["sf_selected"]
add("sfSelLocalities", S["localities_50"], 0, "localities with >= 50 confirmed crossers", "localities")
add("sfSelCountries", S["countries_50"], 0, "their countries", "countries")
for k, r in S["rows"].items():
    add_ci(f"sfSel{SP[k]}Pct", r["pct"], r["pct_lo"], r["pct_hi"], 2,
           f"step frequency, confirmed crossers, {k} (% per tenfold)", "%")
    add_ci(f"sfSel{SP[k]}Share", 100 * r["share_lit"], 100 * r["share_lit_lo"], 100 * r["share_lit_hi"], 1,
           "same, share of the classic relation, literature elasticity (%)", "%")
    add_ci(f"sfSel{SP[k]}ShareLidar", 100 * r["share_lidar"], 100 * r["share_lidar_lo"], 100 * r["share_lidar_hi"], 1,
           "same, share of the classic relation, lidar elasticity (%)", "%")
    add(f"sfSel{SP[k]}N", r["n_localities"], 0, f"localities, {k}", "localities")
for t, nm in (("below_classic", "BelowClassic"), ("below1m", "BelowOneM")):
    r = S["restricted"][t]
    add_ci(f"sfSel{nm}Pct", r["pct"], r["pct_lo"], r["pct_hi"], 2,
           f"confirmed crossers, pooled GHSL, {t} (% per tenfold)", "%")
    add_ci(f"sfSel{nm}Share", r["share_lit"], r["share_lit_lo"], r["share_lit_hi"], 0,
           "same, share (literature elasticity, %)", "%")
    add_ci(f"sfSel{nm}ShareLidar", r["share_lidar"], r["share_lidar_lo"], r["share_lidar_hi"], 0,
           "same, share (lidar elasticity, %)", "%")
    add(f"sfSel{nm}N", r["n_localities"], 0, f"localities, {t}", "localities")
a = S["agreement"]["selected"]
add_ci("sfSelAgreeR", a["r"], a["lo"], a["hi"], 2, "r of locality means, confirmed crossers' step frequency vs "
       "crossing speed", sign=False)
add_ci("sfSelAgreeRc", a["r_corrected"], a["rc_lo"], a["rc_hi"], 2, "same, corrected for unreliability", sign=False)
add("sfSelAgreeN", a["n"], 0, "localities of that r", "localities")

# ------------------------------------------------------------------ octave rule; companion ids
o = R3["octave"]
add("octHalvedN", o["halved_valid"], 0, "valid readings halved by the octave rule (all at 1.30 Hz)", "readings")
add("octHalvedCrossers", o["halved_valid_crossers"], 0, "of those, crossers", "readings")
add("octValidN", o["valid_v2"], 0, "valid readings (denominator)", "readings")
add("octHalvedPct", 100 * o["halved_valid"] / o["valid_v2"], 3, "halved share of valid readings (%)", "%")
k = R3["companion_ids"]
add("compRawIdsPct", 100 * k["raw_unfiltered_share"], 1,
    "crossings whose companion lookup used unfiltered-file ids (%)", "%")
add("compRawIdsN", k["raw_unfiltered"], 0, "same, count", "tracks")
for key, nm in (("companion_video_fe", "Fe"), ("companion_vs_alone", "Alone")):
    x = k[f"joined_{key}"]
    add_ci(f"compJoined{nm}RealPct", x["real_pct"], x["real_pct_lo"], x["real_pct_hi"], 1,
           f"crossing speed, {key}, joined ids only (real %, within-segment constant)", "%")

# ------------------------------------------------------------------ conversion constant by class of city size
if "class_constant" in R3:
    q = R3["class_constant"]
    for kk, v in q["rows"].items():
        add(f"calClass{SP[kk]}RealPct", v["real_pct_class"], 2, f"crossing speed, {kk}, constant by class of city "
            f"size (real % per tenfold)", "%", sign=True)
        add_ci(f"calClass{SP[kk]}Share", 100 * v["share_class"], 100 * v["share_class_lo"], 100 * v["share_class_hi"],
               1, f"crossing speed, {kk}, constant by class of city size (% of the classic relation)", "%")
    add("calClassMaxAbsDiffPp", q["max_abs_share_diff_pp"], 1, "largest change of a speed row's share of the "
        "classic relation, constant by class against one constant (percentage points)", "pp")
    add("calClassMaxUp", q["max_share_class_hi_pct"], 1, "largest upper 95 % limit of the six speed rows, constant "
        "by class (% of the classic relation)", "%")
    add("calClassNoClassLoc", q["localities_without_class"], 0, "speed localities without a GHSL centre (converted "
        "with the one constant)", "localities")

NEW = pd.DataFrame(MAC)
ALL = pd.concat([OLD, NEW], ignore_index=True)
assert ALL.macro.is_unique, ALL[ALL.macro.duplicated()].macro.tolist()
with open(BUILD / "numbers.tex", "w") as f:
    f.write("% Generated by build/numbers_main.py, numbers_robustness.py, numbers_methods.py "
            "and numbers_rates.py. Do not edit by hand.\n")
    for r in ALL.itertuples():
        f.write(f"\\newcommand{{{r.macro}}}{{{tex(str(r.formatted))}}}\n")
ALL.to_csv(BUILD / "numbers.csv", index=False)
print(len(OLD), "+", len(NEW), "macros")


# ------------------------------------------------------------------ table: step frequency of confirmed road crossings
def f2(v, nd=2, sign=True):
    return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}").replace("-", "$-$")


def ci(v, lo, hi, nd=2):
    return f"{f2(v, nd)} [{f2(lo, nd)}, {f2(hi, nd)}]"


RA = R["sf_v2_crossers"]["rows"]
R2 = json.load(open(BUILD / "results_robustness.json"))["robustness"]["sf_v2_crossers"]["rows"]
L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
     r" & \multicolumn{2}{c}{As analysed$^{a}$} & \multicolumn{3}{c}{Confirmed road crossings only} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
     r"Row & Localities & \% per tenfold & Localities & \% per tenfold & Share of classic (\%)$^{b}$ \\", r"\midrule"]
for kk, r in S["rows"].items():
    L.append(f"{SPL[kk]} & {RA[kk]['n_localities']} & {ci(RA[kk]['pct'], RA[kk]['pct_lo'], RA[kk]['pct_hi'])} & "
             f"{r['n_localities']} & {ci(r['pct'], r['pct_lo'], r['pct_hi'])} & "
             f"{ci(100 * r['share_lit'], 100 * r['share_lit_lo'], 100 * r['share_lit_hi'], 0)} \\\\")
L.append(r"\addlinespace")
for t, lab in (("below_classic", "Pooled, GHSL, below 3 million"), ("below1m", "Pooled, GHSL, below 1 million")):
    r, q = S["restricted"][t], R2[f"{t}_pooled"]
    L.append(f"{lab} & {q['n_localities']} & {ci(q['pct'], q['pct_lo'], q['pct_hi'])} & {r['n_localities']} & "
             f"{ci(r['pct'], r['pct_lo'], r['pct_hi'])} "
             f"& {ci(r['share_lit'], r['share_lit_lo'], r['share_lit_hi'], 0)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
TB = BUILD / "tables"
(TB / "supp_sf_selected.tex").write_text("% Generated by build/numbers_rates.py; do not edit.\n" + "\n".join(L) + "\n")
(TB / "supp_sf_selected_note.tex").write_text("% Notes for the caption (generated): Step frequency of crossers (valid "
                                              "readings, drive limit, localities with at least "
                                              "50 readings), slope of the locality mean on log10 population "
                                              "in % of the mean per tenfold, 95 % CI clustered by "
                                              "country. (a) Crossers as analysed: confirmed road crossings and "
                                              "the picks of the original box-based detector. "
                                              "(b) Exponent of step frequency times the literature elasticity of "
                                              "speed with respect to step frequency, divided "
                                              "by the classic exponent at our mean speed; lidar elasticity in "
                                              "the macros sfSel*ShareLidar. Rows below 3 and 1 "
                                              "million: localities matched to a GHSL centre of that size, % "
                                              "of the mean of all localities' means.\n")
print("table supp_sf_selected written")

"""Shared inputs and functions of the paper's calculations.

The analysis functions (ols_cluster, loc_table, row, mixed, within_video, control_row, loclin) are taken verbatim from
upstream/city_size/city_size_analysis.py by parsing its source and executing only those function definitions, so the
two cannot drift apart. The measure loading below repeats that script's top-level code (it runs on import).
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from footage import drive_hours  # noqa: E402
from paths import HERE, INPUTS, OUTPUT, label  # noqa: E402,F401

BUILD = OUTPUT

# Crossing speeds at the exact frame rate of each video, and the stored results that depend on them. NAME_RATE holds
# the
# speeds at the whole-number rate in the name of the detection file; only the comparison in rate_results.py uses them.
SP = {"table": INPUTS / "crossings/reliable_crossings.csv.gz", "picks": INPUTS / "crossings/picks.csv.gz",
      "companion": INPUTS / "crossings/companions.csv.gz", "rows": INPUTS / "city_size/rows_P_speed.csv",
      "json": INPUTS / "city_size/results_P_speed.json", "controls": INPUTS / "city_size/controls_P_speed.csv",
      "wealth_rows": INPUTS / "wealth/wealth_rows.csv", "wealth_city_size": INPUTS / "wealth/wealth_city_size.csv",
      "agree": INPUTS / "step_frequency/agreement_with_speed.csv", "field_test": INPUTS / "field/wiseman_P_speed.json",
      "field3": INPUTS / "field/levine_P_speed.json"}
NAME_RATE = {"table": INPUTS / "crossings/reliable_crossings_name_rate.csv.gz",
             "picks": INPUTS / "crossings/picks_name_rate.csv.gz"}
SP_SRC = {k: label(v) for k, v in SP.items()}
# persons per minute of a segment, joined to the step-frequency tracks: a fact of the segment, not a speed. Kept from
# the
# table it always came from, so the step-frequency numbers do not depend on which crossings have a reliable speed.
SEGMENT_CROWDING = INPUTS / "crossings/reliable_crossings_name_rate.csv.gz"

LIMIT = 4.5
FT = 0.3048
CAL = json.load(open(BUILD / "calibration.json"))
AD = CAL["average_derivative"]            # contrasts WITHIN a video (solo response)
CS = CAL["common_shift"]                   # differences BETWEEN localities or videos (common-shift constant)
KAPPA = CS["value"]
WSC = CAL["within_segment"]                # contrasts WITHIN a segment of dashcam data (AD_L x E_solo_X / E_solo_L)
WS = WSC["value"]
CONST = {"within": {"point": WS, "ci95": WSC["ci95"], "mu": WSC["lognormal_mu"], "sigma": WSC["lognormal_sigma"]},
         "between": {"point": KAPPA, "ci95": CS["ci95"], "mu": CS["lognormal_mu"], "sigma": CS["lognormal_sigma"]}}


def const_draws(kind, seed):
    """Log-normal draws of a conversion constant. The same seed gives the same standard normals for both kinds."""
    c = CONST[kind]
    return np.exp(np.random.default_rng(seed).normal(c["mu"], c["sigma"], CAL["draws"]))


# --------------------------------------------------------------------------------- functions of the city-size analysis
_CSA = HERE / "upstream/city_size/city_size_analysis.py"
_SRC = _CSA.read_text()
_WANT = {"ols_cluster", "loc_table", "real_units", "row", "mixed", "within_video", "control_row", "loclin", "plist",
         "plist2"}
NS = {"np": np, "pd": pd, "json": json, "re": re}
from scipy import optimize, stats  # noqa: E402
NS.update(optimize=optimize, stats=stats)
_mod = ast.Module(body=[n for n in ast.parse(_SRC).body if isinstance(n, ast.FunctionDef) and n.name in _WANT],
                  type_ignores=[])
exec(compile(_mod, str(_CSA), "exec"), NS)
assert _WANT <= set(NS), _WANT - set(NS)


def set_globals(real, rng_seed=20261215, ad_point=None, kind="between"):
    """Globals those functions read. real=True only for crossing speed. ad_point None = calibration.json.
    kind: 'between' (common-shift constant; rows across localities/videos) or 'within' (within-segment constant)."""
    rng = np.random.default_rng(rng_seed)
    c = CONST[kind]
    a = c["point"] if ad_point is None else ad_point
    lo, hi = c["ci95"]
    NS.update(REAL=real, RNG=rng, ND=CAL["draws"], AD_POINT=a, AD_LO=lo, AD_HI=hi,
              ADD=np.exp(rng.normal(c["mu"], c["sigma"], CAL["draws"])),
              CLASSIC=0.86 * FT, SEED=rng_seed, KIND=kind)


def use_constant(kind):
    """Switch the conversion constant of those functions without touching their RNG stream (the draws use the same
    standard normals as set_globals made)."""
    c = CONST[kind]
    NS.update(AD_POINT=c["point"], AD_LO=c["ci95"][0], AD_HI=c["ci95"][1], ADD=const_draws(kind, NS["SEED"]),
              KIND=kind)


ols_cluster = NS["ols_cluster"]
plist, plist2 = NS["plist"], NS["plist2"]

# --------------------------------------------------------------------------------------------- locality info
MAP = INPUTS / "localities/mapping.csv"
mp = pd.read_csv(MAP)
info = mp.set_index("id")[["locality", "country", "iso3", "continent", "lat", "lon",
                           "population_locality"]].copy() if "lon" in mp.columns else mp.set_index("id")[
                               ["locality", "country", "iso3", "continent", "lat", "population_locality"]].copy()
G = pd.read_csv(INPUTS / "localities/ghsl_match.csv").set_index("id")
info = info.join(G[["ucdb_id", "ucdb_name", "ucdb_pop", "ucdb_area_km2", "match"]])
info["lpop_map"] = np.log10(info.population_locality.where(info.population_locality > 0))
info["lpop_ghsl"] = np.log10(info.ucdb_pop.where(info.ucdb_pop > 0))
info["ldens_ghsl"] = np.log10((info.ucdb_pop / info.ucdb_area_km2).where(info.ucdb_pop > 0))
cen = info.dropna(subset=["ucdb_id"])
mx = cen.groupby("ucdb_id").population_locality.transform("max")
nloc = cen.groupby("ucdb_id").population_locality.transform("size")
info["suburb"] = False
info.loc[cen.index, "suburb"] = (cen.population_locality < mx) & (nloc > 1)
gdp = pd.read_csv(INPUTS / "localities/gdp_per_head.csv").set_index("id")
info["lppp"] = np.log10(gdp.gdp_pc_ppp2021).reindex(info.index)
info.loc[info.iso3 == "CUB", "lppp"] = np.nan          # as wealth_checks.py
NS["info"] = info

vid_year, vid_ch = {}, {}
for r in mp.itertuples():
    vids, yrs, chs = plist(r.videos), plist(r.upload_date), plist(r.channel)
    for i, v in enumerate(vids):
        if i < len(yrs) and yrs[i][-4:].isdigit() and int(yrs[i][-4:]) >= 2005:
            vid_year[v] = int(yrs[i][-4:])
        if i < len(chs):
            vid_ch.setdefault(v, chs[i])
DR = drive_hours(pl.read_csv(MAP, infer_schema_length=0))

MEASURES = {"P_speed": "Crossing speed", "sf_v2_crossers": "Step frequency, crossers",
            "sf_v2_footpath": "Step frequency, footpaths"}
UNITS = {"P_speed": "m/s", "sf_v2_crossers": "Hz", "sf_v2_footpath": "Hz"}


def load_measure(M, table=None):
    """Track table of a measure as city_size_analysis.py builds it (column y = value; loc, iso3, video, segment).
    table: speeds from this file instead of SP["table"]."""
    if M == "P_speed":
        X = pd.read_csv(table or SP["table"], dtype={"video": str, "track": str})
        X = X[~(X.drive_hours > LIMIT)].rename(columns={"locality_id": "loc", "speed": "y"})
    else:
        _, est, meas = M.split("_")
        X = pd.read_csv(INPUTS / f"step_frequency/tracks_{est}.csv.gz", dtype={"track": str})
        X = X[(X.crosser.astype(bool) == (meas == "crossers")) & X["loc"].notna()].copy()
        X["track"] = X.track.astype(str).str.replace(r"\.0$", "", regex=True)
        X["video"] = X.stem.str.rsplit("_", n=2).str[0]
        X["segment"] = X.stem
        X["hours"] = X.video.map(lambda v: DR.get(v, (None, np.nan))[1])
        X = X[~(X.hours > LIMIT)]
        X["loc"] = X["loc"].astype(int)
        X["iso3"] = X["loc"].map(info.iso3)
        X["channel"] = X.video.map(vid_ch).fillna(X.video)
        X = X.rename(columns={"cad_hz": "y", "med_h": "median_height"})
        PKC = pd.read_csv(SEGMENT_CROWDING,
                          usecols=["segment", "persons_per_min"]).drop_duplicates("segment")
        X["persons_per_min"] = X.segment.map(PKC.set_index("segment").persons_per_min)
    X["year"] = X.video.map(vid_year)
    return X


def fmt(x, nd=2):
    return f"{x:+.{nd}f}".replace("-", "−") if isinstance(x, (float, int, np.floating)) else str(x)

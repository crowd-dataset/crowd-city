"""Checks of the calculated numbers against each other and against published values. Run last.
Writes output/checks.csv; exits 1 if any check fails (the reproduction checks included)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, OUTPUT  # noqa: E402

BUILD = OUTPUT
N = pd.read_csv(BUILD / "numbers.csv", keep_default_na=False).set_index("macro")
out = []


def check(name, ok, value, rule):
    out.append({"check": name, "ok": bool(ok), "value": value, "rule": rule})


def v(m):
    return float(N.loc["\\" + m, "value"])


# the maxima the text gives, recomputed from the rows (city_size_rows.csv, 18 main rows).
ROWS = pd.read_csv(BUILD / "data" / "city_size_rows.csv")
ROWS = ROWS[ROWS.spec.isin(["pooled_ghsl", "pooled_map", "within_ghsl", "within_map", "gdp_ghsl", "gdp_map"])]
sp_ = ROWS.measure == "P_speed"
mx_lit = float((100 * ROWS.share_hi.where(sp_, ROWS.share_lit_hi)).max())
mx_lid = float((100 * ROWS.share_hi.where(sp_, ROWS.share_lidar_hi)).max())
check("largest upper CI end, 18 main rows, literature elasticity = mainShareMaxCiUpper", len(ROWS) == 18 and
      abs(v("mainShareMaxCiUpper") - mx_lit) < 1e-6, f"{mx_lit:.2f} (macro {v('mainShareMaxCiUpper'):.2f})",
      "macro equals the maximum recomputed from city_size_rows.csv")
check("largest upper CI end, 18 main rows, lidar elasticity = mainShareMaxCiUpperLidar", len(ROWS) == 18 and
      abs(v("mainShareMaxCiUpperLidar") - mx_lid) < 1e-6, f"{mx_lid:.2f} (macro {v('mainShareMaxCiUpperLidar'):.2f})",
      "macro equals the maximum recomputed from city_size_rows.csv")
# the refit of the 15 classic places (values of the original's Fig. 1 caption) reproduces the published equation the
# build uses
import json  # noqa: E402
LIT = json.load(open(BUILD / "results_main.json"))["literature"]
for m, key, tol in (("classicRefitAllFts", "classic_fts_per_tenfold", 0.01), ("classicRefitAllIntercept",
                                                                              "classic_intercept_fts", 0.02),
                    ("classicRefitAllR", "classic_r", 0.02)):
    check(f"classic refit reproduces the published {key}", abs(v(m) - LIT[key]) <= tol, f"{v(m):.4f} vs {LIT[key]}",
          f"within {tol}")
check("classic refit uses the 15 places", v("classicRefitAllN") == LIT["classic_places"], v("classicRefitAllN"),
      "= classic_places")
check("classic refit reproduces the published r squared", abs(v("classicRefitAllRsq") - LIT["classic_r2"]) <= 0.005,
      f"{v('classicRefitAllRsq'):.4f} vs {LIT['classic_r2']}", "within 0.005")
check("classic places sum to the published number of pedestrians", v("classicWalkers") == LIT["classic_walkers"],
      v("classicWalkers"), "= classic_walkers")
check("classic places above 200,000: mean time as in the original text (9.8 s)", abs(v("classicCityMeanTime") - 9.8) <
      0.05, f"{v('classicCityMeanTime'):.3f}", "9.8 s within 0.05")
# Levine and Norenzayan 1999: no correlation of their country speeds
# with our three measures whose 95 % CI excludes zero; their speeds rose with GDP per head (CI above zero) and not with
# population (CI includes zero); their table as read (mean 1.37 m/s, SD 0.144 m/s over 31 countries); the matching file
# was written before the first join, and the runs used that file.
for t in ("Speed", "SfCross", "SfFoot"):
    check(f"Levine x {t}: 95 % CI includes zero", v(f"fieldLev{t}RhoLo") < 0 < v(f"fieldLev{t}RhoHi"),
          f"[{v(f'fieldLev{t}RhoLo'):.3f}, {v(f'fieldLev{t}RhoHi'):.3f}]", "lower < 0 < upper")
check("Levine speed x log10 GDP per head: CI above zero", v("fieldLevGdpRhoLo") > 0, f"{v('fieldLevGdpRhoLo'):.3f}",
      "lower > 0")
for t in ("Pop", "PopGhsl"):
    check(f"Levine speed x {t}: CI includes zero", v(f"fieldLev{t}RhoLo") < 0 < v(f"fieldLev{t}RhoHi"),
          f"[{v(f'fieldLev{t}RhoLo'):.3f}, {v(f'fieldLev{t}RhoHi'):.3f}]", "lower < 0 < upper")
check("Levine table: 31 countries, mean 1.37 m/s, SD 0.144 m/s", v("fieldLevineN") == 31 and
      abs(v("fieldLevSpeedMean") - 1.37) < 0.005 and abs(v("fieldLevSpeedSD") - 0.144) < 0.0005,
      f"{v('fieldLevineN'):.0f}, {v('fieldLevSpeedMean'):.4f}, {v('fieldLevSpeedSD'):.4f}", "as read from the paper")
import hashlib  # noqa: E402
sha = hashlib.sha256((INPUTS / "field/levine_matching.csv").read_bytes()).hexdigest()
fj = (INPUTS / "field/levine_matching_record.txt").read_text()
runs_sha = {json.load(open(INPUTS / f"field/levine_{m}.json"))["matching_sha256"] for m in ("P_speed",
                                                                                            "sf_v2_crossers",
                                                                                            "sf_v2_footpath")}
check("Levine matching file unchanged since it was recorded before the first join, and used by all runs",
      sha in fj and runs_sha == {sha}, sha[:12], "sha256 = levine_matching_record.txt = levine_*.json")
# reproduction checks
R = pd.read_csv(BUILD / "reproduction.csv")
check("reproduction checks all pass", R.ok.all(), f"{int(R.ok.sum())}/{len(R)}", "every row ok")
C = pd.DataFrame(out)
C.to_csv(BUILD / "checks.csv", index=False)
bad = C[~C.ok]
print(bad.to_string() if len(bad) else f"all {len(C)} build checks pass")
sys.exit(1 if len(bad) else 0)

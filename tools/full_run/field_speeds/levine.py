"""Field walking speeds of Levine and Norenzayan (1999) against our measures, with Wiseman (2006).

The rules were written before any Levine value was seen; code from wiseman_step_frequency.py with these changes only:
  - measures: P_speed, step frequency v2 of crossers and of footpath walkers (the rules named v1: the one deviation);
  - the Levine table's own columns (cities, walk_time_s over 60 ft) and levine_matching.csv (written by name before any
    join); a country for which the study names several cities gets the mean of those named cities' locality means
    that pass the threshold, else the country mean;
  - the RNG is re-seeded (20261215) for every test, so each result does not depend on which tests ran before it;
  - GDP per head PPP (constant 2021 $) for the measurement years from the World Bank.
  python levine.py --measure P_speed|sf_v2_crossers|sf_v2_footpath [--wiseman-only]
Writes levine_<measure>[_wiseman_only].json and levine_<measure>_matched.csv."""
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--measure", default="P_speed")
ap.add_argument("--wiseman-only", action="store_true")
A = ap.parse_args()
SEED = 20261215
mp = pd.read_csv(INPUTS / "localities/mapping.csv")
mp["key"] = mp.locality + "|" + mp.state.astype(str) + "|" + mp.country
ctry = mp.set_index("id").country
FT60 = 18.288


def measure(name):
    if name == "P_speed":
        P = pd.read_csv(INPUTS / "crossings/reliable_crossings.csv.gz")
        P = P[~(P.drive_hours > 4.5)]
        return P.groupby("locality_id").speed.agg(["mean", "size"]).rename(columns={"size": "n"})
    if name in ("sf_v2_crossers", "sf_v2_footpath"):
        return pd.read_csv(INPUTS / f"field/locality_means_{name}.csv").set_index("loc")[["mean", "n"]]
    raise SystemExit(f"unknown measure {name}")


def studies():
    W = pd.read_csv(INPUTS / "field/wiseman_2006.csv")
    M = pd.read_csv(INPUTS / "field/wiseman_matching.csv")
    W = W.merge(M[["rank", "matched"]], on="rank")
    W["key"] = W.matched.astype(str).str.split(" (", regex=False).str[0]
    W = W.assign(study="Wiseman 2006", speed_field=FT60 / W.seconds_60ft, year=2006.0)
    W["locs"] = W.key.map(dict(zip(mp.key, mp.id))).map(lambda v: [int(v)] if v == v else [])
    out = [W[["study", "city", "country", "locs", "speed_field", "year"]]]
    if not A.wiseman_only:
        L = pd.read_csv(INPUTS / "field/levine_1999.csv", comment="#")
        Lm = pd.read_csv(INPUTS / "field/levine_matching.csv")
        L = L.merge(Lm[["country", "cities", "locality_ids"]], on=["country", "cities"], how="left", validate="1:1")
        assert L.locality_ids.notna().all()
        L["locs"] = L.locality_ids.astype(str).map(lambda s: [int(x) for x in s.split(";")])
        L = L.assign(study="Levine 1999", city=L.cities, speed_field=L.distance_ft * 0.3048 / L.walk_time_s,
                     year=(L.year_from + L.year_to) / 2)
        out.append(L[["study", "city", "country", "locs", "speed_field", "year"]])
    F = pd.concat(out, ignore_index=True)
    F["country_m"] = [ctry[loc[0]] if loc else c for loc, c in zip(F.locs, F.country)]
    return F


def sp(x, y, strata=None):
    rng = np.random.default_rng(SEED)
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float), "s": strata if strata is not None
                      else 0}).dropna()
    if strata is not None:  # ranks within study
        d["x"] = d.groupby("s").x.rank(pct=True)
        d["y"] = d.groupby("s").y.rank(pct=True)
    rho = stats.spearmanr(d.x, d.y)[0]
    perm = []
    for _ in range(20000):
        yy = d.groupby("s").y.transform(lambda z: rng.permutation(z.values))
        perm.append(stats.spearmanr(d.x, yy)[0])
    bs = []
    for _ in range(5000):
        k = np.concatenate([rng.choice(g, len(g)) for g in d.groupby("s").indices.values()])
        s = stats.spearmanr(d.x.values[k], d.y.values[k])[0]
        if s == s:
            bs.append(s)
    return {"n": int(len(d)), "rho": float(rho), "p_one_sided_positive": float((np.sum(np.array(perm) >= rho) + 1) /
                                                                               (len(perm) + 1)),
            "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}


F = studies()
Lm = measure(A.measure)
ok = Lm[Lm.n >= 30].copy()
ok["country"] = ok.index.map(ctry)
cmean = ok.groupby("country")["mean"].mean()
v, how, used = [], [], []
for r in F.itertuples():
    hit = [loc for loc in r.locs if loc in ok.index]
    if hit:
        v.append(float(ok.loc[hit, "mean"].mean()))
        how.append("locality")
        used.append(";".join(map(str, hit)))
    elif r.country_m in cmean.index:
        v.append(cmean[r.country_m])
        how.append("country")
        used.append("")
    else:
        v.append(np.nan)
        how.append("none")
        used.append("")
F["ours"], F["how"], F["locs_used"] = v, how, used
res = {"measure": A.measure, "studies": F.study.value_counts().to_dict(), "seed_per_test": SEED,
       "matching_sha256": None if A.wiseman_only
       else __import__("hashlib").sha256((INPUTS / "field/levine_matching.csv").read_bytes()).hexdigest()}
for s_, d in F.groupby("study"):
    res[s_] = sp(d.speed_field, d.ours) | {"matched_by": d.how.value_counts().to_dict()}
if F.study.nunique() > 1:
    res["pooled_within_study_ranks"] = sp(F.speed_field, F.ours,
                                          strata=F.study.values) | {"matched_by": F.how.value_counts().to_dict()}
if "Levine 1999" in set(F.study) and A.measure == "P_speed":   # field-internal gradients: independent of our measure
    d = F[F.study == "Levine 1999"].copy()
    popm = mp.set_index("id").population_locality
    G = pd.read_csv(INPUTS / "localities/ghsl_match.csv").set_index("id").ucdb_pop
    # several named cities: mean of the named cities' log10 populations

    def lmean(s):
        a = [np.log10(x) for x in s if x == x and x > 0]
        return float(np.mean(a)) if len(a) else np.nan

    d["lpop"] = [lmean(popm.reindex(loc).values) for loc in d.locs]
    d["lpop_ghsl"] = [lmean(G.reindex(loc).values) for loc in d.locs]
    iso = d.locs.map(lambda loc: mp.set_index("id").iso3[loc[0]])
    wb = pd.read_csv(INPUTS / "economy/world_bank_gdp_ppp_1990_2004.csv")
    yr = int(np.round(d.year.mean()))   # as wiseman_step_frequency.py: mean measurement year (1993.5 -> 1994)
    g = wb[wb.year == yr].dropna(subset=["value"]).set_index("iso3").value
    d["lppp"] = np.log10(iso.map(g))
    gm = wb[wb.year.between(1992, 1995)].dropna(subset=["value"]).groupby("iso3").value.apply(
        lambda s: np.log10(s).mean())
    d["lppp_9295"] = iso.map(gm)
    res["levine_gdp_year_used"] = yr
    res["levine_gdp_missing"] = sorted(set(iso[d.lppp.isna()]))
    res["levine_field_vs_log10_population_mapping"] = sp(d.lpop, d.speed_field)
    res["levine_field_vs_log10_population_ghsl"] = sp(d.lpop_ghsl, d.speed_field)
    res["levine_field_vs_log10_gdp_ppp"] = sp(d.lppp, d.speed_field)
    res["levine_field_vs_log10_gdp_ppp_mean_1992_1995"] = sp(d.lppp_9295, d.speed_field)
    res["levine_field_speed_mean_sd"] = [float(d.speed_field.mean()), float(d.speed_field.std())]
    d[["country", "city", "speed_field", "lpop", "lpop_ghsl", "lppp",
       "lppp_9295"]].to_csv(remade("field/levine_internal.csv"), index=False)
tag = A.measure + ("_wiseman_only" if A.wiseman_only else "")
F.assign(locs=F.locs.map(lambda loc: ";".join(map(str, loc)))).to_csv(remade(f"field/levine_{tag}_matched.csv"),
                                                                      index=False)
json.dump(res, open(remade(f"field/levine_{tag}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))

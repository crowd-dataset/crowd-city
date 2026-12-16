"""Field walking speeds of Wiseman (2006) against the step frequency of the localities.

  python wiseman_step_frequency.py --measure sf_v2_crossers|sf_v2_footpath
Inputs: field/wiseman_2006.csv, wiseman_matching.csv (matched = mapping key 'locality|state|country' or empty) and
field/locality_means_<measure>.csv (loc, mean, n). Writes wiseman_<measure>.json and wiseman_<measure>_matched.csv."""
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--measure", default="sf_v2_crossers")
A = ap.parse_args()
rng = np.random.default_rng(20261215)
mp = pd.read_csv(INPUTS / "localities/mapping.csv")
mp["key"] = mp.locality + "|" + mp.state.astype(str) + "|" + mp.country
ctry = mp.set_index("id").country


def measure(name):
    return pd.read_csv(INPUTS / f"field/locality_means_{name}.csv").set_index("loc")[["mean", "n"]]


def studies():
    W = pd.read_csv(INPUTS / "field/wiseman_2006.csv")
    M = pd.read_csv(INPUTS / "field/wiseman_matching.csv")
    W = W.merge(M[["rank", "matched"]], on="rank")
    W["key"] = W.matched.astype(str).str.split(" (", regex=False).str[0]
    W = W.assign(study="Wiseman 2006", speed_field=18.288 / W.seconds_60ft, year=2006)[["study", "city", "country",
                                                                                        "key", "speed_field", "year"]]
    out = [W]
    F = pd.concat(out, ignore_index=True)
    F["loc"] = F.key.map(dict(zip(mp.key, mp.id)))
    F["country_m"] = F["loc"].map(ctry).fillna(F.country)
    return F


def sp(x, y, strata=None):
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
v, how = [], []
for r in F.itertuples():
    if r.loc == r.loc and int(r.loc) in ok.index:
        v.append(ok.loc[int(r.loc), "mean"])
        how.append("locality")
    elif r.country_m in cmean.index:
        v.append(cmean[r.country_m])
        how.append("country")
    else:
        v.append(np.nan)
        how.append("none")
F["ours"], F["how"] = v, how
res = {"measure": A.measure, "studies": F.study.value_counts().to_dict()}
for s_, d in F.groupby("study"):
    res[s_] = sp(d.speed_field, d.ours) | {"matched_by": d.how.value_counts().to_dict()}
if F.study.nunique() > 1:
    res["pooled_within_study_ranks"] = sp(F.speed_field, F.ours, strata=F.study.values)
# field-internal gradients (Levine only, when present)
if "Levine 1999" in set(F.study):
    d = F[F.study == "Levine 1999"].copy()
    pop = d["loc"].map(mp.set_index("id").population_locality)
    d["lpop"] = np.log10(pop.where(pop > 0))
    G = pd.read_csv(INPUTS / "localities/ghsl_match.csv").set_index("id")
    d["lpop_ghsl"] = np.log10(d["loc"].map(G.ucdb_pop))
    # 2005+: earlier years need another file
    wb = pd.read_csv(INPUTS / "economy/world_bank_gdp_per_head_2005_2024.csv")
    wb = wb[wb.indicator == "NY.GDP.PCAP.PP.KD"]
    iso = d["loc"].map(mp.set_index("id").iso3)
    yr = int(np.round(d.year.mean())) if d.year.notna().any() else None
    g = wb[wb.year == max(yr or 0, wb.year.min())].drop_duplicates("iso3").set_index("iso3").value
    d["lppp"] = np.log10(iso.map(g))
    res["levine_gdp_year_used"] = int(max(yr or 0, wb.year.min()))
    res["levine_field_vs_log10_population_mapping"] = sp(d.lpop, d.speed_field)
    res["levine_field_vs_log10_population_ghsl"] = sp(d.lpop_ghsl, d.speed_field)
    res["levine_field_vs_log10_gdp_ppp"] = sp(d.lppp, d.speed_field)
tag = Path(A.measure).stem
F.to_csv(remade(f"field/wiseman_{tag}_matched.csv"), index=False)
json.dump(res, open(remade(f"field/wiseman_{tag}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))

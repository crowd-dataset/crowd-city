"""Field walking speeds of Wiseman (2006) against crossing speed and the first definition of step frequency; the field
speeds' own relation to log10 population and GDP PPP 2006. The matching of places was fixed before the comparison."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402

rng = np.random.default_rng(20261215)
mp = pd.read_csv(INPUTS / "localities/mapping.csv")
mp["key"] = mp.locality + "|" + mp.state.astype(str) + "|" + mp.country
W = pd.read_csv(INPUTS / "field/wiseman_2006.csv")
M = pd.read_csv(INPUTS / "field/wiseman_matching.csv")
W = W.merge(M[["rank", "matched"]], on="rank")
W["key"] = W.matched.astype(str).str.split(" (", regex=False).str[0]
W["loc"] = W.key.map(dict(zip(mp.key, mp.id)))
W["country_m"] = W["loc"].map(mp.set_index("id").country).fillna(W.country)
W["speed_field"] = 18.288 / W.seconds_60ft
# measures (locality means)
P = pd.read_csv(INPUTS / "crossings/reliable_crossings.csv.gz")
P = P[~(P.drive_hours > 4.5)]
pm = P.groupby("locality_id").speed.agg(["mean", "size"]).rename(columns={"size": "n"})
cm = pd.read_csv(INPUTS / "step_frequency/locality_means_v1.csv", index_col=0)
meas = {"P_speed": pm, "footpath_sf_v1": cm.loc["other"].set_index("loc")[["mean", "n"]],
        "crossers_sf_v1": cm.loc["crossers"].set_index("loc")[["mean", "n"]]}
ctry = mp.set_index("id").country
out = {"n_field": int(len(W)), "unmatched": W.loc[W["loc"].isna(), "city"].tolist()}
for name, L in meas.items():
    ok = L[L.n >= 30].copy()
    ok["country"] = ok.index.map(ctry)
    cmean = ok.groupby("country")["mean"].mean()
    v, how = [], []
    for r in W.itertuples():
        if r.loc == r.loc and int(r.loc) in ok.index:
            v.append(ok.loc[int(r.loc), "mean"])
            how.append("locality")
        elif r.country_m in cmean.index:
            v.append(cmean[r.country_m])
            how.append("country")
        else:
            v.append(np.nan)
            how.append("none")
    W[name] = v
    W[name + "_how"] = how
pop = W["loc"].map(mp.set_index("id").population_locality)
W["lpop"] = np.log10(pop.where(pop > 0))
wb = pd.read_csv(INPUTS / "economy/world_bank_gdp_per_head_2005_2024.csv")
g06 = wb[(wb.indicator == "NY.GDP.PCAP.PP.KD") & (wb.year == 2006)].drop_duplicates("iso3").set_index("iso3").value
iso = W["loc"].map(mp.set_index("id").iso3)
iso = iso.fillna(W.country.map({"Yemen": "YEM", "Malawi": "MWI"})).fillna("none")
W["lppp2006"] = np.log10(iso.map(g06))


def sp(x, y):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    rho = stats.spearmanr(d.x, d.y)[0]
    perm = np.array([stats.spearmanr(d.x, rng.permutation(d.y.values))[0] for _ in range(20000)])
    bs = []
    for _ in range(5000):
        k = rng.integers(0, len(d), len(d))
        s = stats.spearmanr(d.x.values[k], d.y.values[k])[0]
        if s == s:
            bs.append(s)
    return {"n": int(len(d)), "rho": float(rho), "p_one_sided_positive": float((np.sum(perm >= rho) + 1) /
                                                                               (len(perm) + 1)),
            "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}


for name in meas:
    out[name] = sp(W.speed_field, W[name]) | {"matched_by": W[name + "_how"].value_counts().to_dict()}
out["field_vs_log10_population"] = sp(W.lpop, W.speed_field)
out["field_vs_log10_gdp_ppp_2006"] = sp(W.lppp2006, W.speed_field)
W.to_csv(remade("field/wiseman_P_speed_matched.csv"), index=False)
json.dump(out, open(remade("field/wiseman_P_speed.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

"""Agreement of locality step frequency (locality_analysis.py's locality means, v1/v2/strict, crossers/footpath) with
crossing speed (localities_P_speed.csv: after the 4.5 h drive limit, >= 50 per locality). r (Pearson) with a Fisher 95
%
CI; reliabilities by split-half over videos within locality (200 random splits, Spearman-Brown), both computed on the
joined localities; r corrected = r / sqrt(rel_P rel_SF), CI = Fisher bounds / same factor."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402
rng = np.random.default_rng(9)
P = pd.read_csv(INPUTS / "crossings/reliable_crossings.csv.gz", usecols=["video", "locality_id", "speed",
                                                                         "drive_hours"])
P = P[~(P.drive_hours > 4.5)].rename(columns={"locality_id": "loc"})
PL = pd.read_csv(INPUTS / "city_size/localities_P_speed.csv", index_col=0)["mean"]


def split_half(V, locs):  # V: loc, video, s (sum), n
    V = V[V["loc"].isin(locs) & (V.n > 0)]
    V = V[V.groupby("loc").video.transform("size") >= 2]
    rs = []
    for _ in range(200):
        V = V.assign(half=rng.integers(0, 2, len(V)))
        h = V.groupby(["loc", "half"])[["s", "n"]].sum()
        h = (h.s / h.n).unstack().dropna()
        r = np.corrcoef(h[0], h[1])[0, 1]
        rs.append(2 * r / (1 + r))
    return float(np.mean(rs)), int(V["loc"].nunique())


PV = P.groupby(["loc", "video"]).speed.agg(s="sum", n="size").reset_index()
SEG = {"v1": INPUTS / "step_frequency/segment_stats_v1.csv.gz",
       "v2": INPUTS / "step_frequency/segment_stats_v2.csv.gz", "strict": INPUTS /
       "step_frequency/segment_stats_strict.csv.gz"}
out = []
for est, f in SEG.items():
    S = pd.read_csv(f)
    S["video"] = S.stem.str.rsplit("_", n=2).str[0]
    LM = pd.read_csv(INPUTS / f"step_frequency/locality_means_{est}.csv", index_col=[0, 1])
    for meas, lab in (("crossers", "crossers"), ("other", "footpath")):
        lm = LM.loc[meas]["mean"]
        lm.index = lm.index.astype(int)
        j = pd.concat([lm.rename("sf"), PL.rename("p")], axis=1, join="inner").dropna()
        r = float(j.corr().iloc[0, 1])
        n = len(j)
        z = np.arctanh(r)
        lo, hi = np.tanh(z - 1.96 / np.sqrt(n - 3)), np.tanh(z + 1.96 / np.sqrt(n - 3))
        Sv = S[S.measure == meas].dropna(subset=["loc"]).groupby(["loc", "video"])[["c",
                                                                                    "n_valid"]].sum().reset_index()
        Sv = Sv.rename(columns={"c": "s", "n_valid": "n"})
        Sv["loc"] = Sv["loc"].astype(int)
        rel_sf, n1 = split_half(Sv, j.index)
        rel_p, n2 = split_half(PV, j.index)
        k = np.sqrt(rel_sf * rel_p)
        out.append({"estimator": est, "measure": lab, "n_localities": n, "r": r, "r_lo": lo, "r_hi": hi,
                    "rel_sf": rel_sf, "rel_p": rel_p, "r_corrected": r / k, "rc_lo": lo / k, "rc_hi": hi / k,
                    "rel_localities": [n1, n2]})
T = pd.DataFrame(out)
T.to_csv(remade("step_frequency/agreement_with_speed.csv"), index=False, float_format="%.4g")
print(T.round(3).to_string())

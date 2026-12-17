"""picks and reliable crossings with speeds at the exact frame rate (selection of crossings unchanged)."""
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
d = pd.read_csv(INPUTS / "crossings/exact_rate_replay.csv.gz", dtype={"track": str})
print(d.groupby(["kind", "status"]).size().to_string())
picks = pd.read_csv(INPUTS / "crossings/picks_name_rate.csv.gz", dtype={"track": str, "video": str})
K = ["segment", "track"]
assert not picks.duplicated(K).any()
n = d[d.kind == "name"].merge(picks, on=K, how="left")
x = d[d.kind == "exact"]
assert not x.duplicated(K).any()
print("control: rows", len(n), "missing", int(n.valid.isna().sum()), "status same",
      float(((n.status == "valid") == (n.valid == 1)).mean()), "max|diff|", float((n.speed - n.speed_P).abs().max()))
P = picks.merge(x[K + ["fps", "status", "speed", "duration_s", "uncertainty", "median_height"]], on=K, how="left",
                suffixes=("", "_x"))
m = P.status.notna()
v0 = P.valid == 1
old = P.speed_P.copy()
P["fps_name"] = P.fps
P.loc[m, "valid"] = (P.status[m] == "valid").astype(int)
P.loc[m, "speed_P"] = P.speed[m].where(P.status[m] == "valid")
for c in ("fps", "duration_s", "median_height"):
    P.loc[m, c] = P[c + "_x"][m]
P.loc[m, "speed_uncertainty"] = P.uncertainty[m]
v1 = P.valid == 1
print("picks recomputed", int(m.sum()), "of", len(P), "| valid before", int(v0.sum()), "after", int(v1.sum()),
      "gained", int((v1 & ~v0).sum()), "lost", int((v0 & ~v1).sum()))
b = v0 & v1
df = (P.speed_P - old)[b]
print("both valid: mean change %.5f m/s, |change|>0.05: %d" % (df.mean(), (df.abs() > .05).sum()))
P[picks.columns.tolist() + ["fps_name"]].to_csv(remade("crossings/picks.csv.gz"), index=False)

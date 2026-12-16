"""Join the criteria of candidates_synthetic_lidar.py (1, 2) and candidates_footage.py (3, 4) into candidates.csv.

Added columns: fv_max = largest share of valid vehicle tracks (car, bus, truck); edge3 = no pile-up at the band edges
for
these; all4 = all four criteria; <class>_loR / _hiR = density of readings at the low / high band edge over the density
between. The choice rule takes the candidate with the most valid person tracks among those that pass."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402

KEY = ["q", "m", "octave", "dom", "dur", "h"]
VEHICLES = ["car", "bus", "truck"]
F = pd.read_csv(INPUTS / "step_frequency/candidates_footage.csv")
C = F.merge(pd.read_csv(INPUTS / "step_frequency/candidates_synthetic_lidar.csv"), on=KEY, how="left", validate="1:1")
C["fv_max"] = C[[f"fv_{c}" for c in VEHICLES]].max(axis=1)
C["edge3"] = C[[f"edgeok_{c}" for c in VEHICLES]].all(axis=1)
C["all4"] = C.crit1 & C.crit2 & C.crit3 & C.crit4
for c in [*VEHICLES, "person"]:
    d = C[f"edge_{c}"].str.split("/", expand=True).astype(float)
    C[f"{c}_loR"], C[f"{c}_hiR"] = d[0] / d[1], d[2] / d[1]
C.to_csv(remade("step_frequency/candidates.csv"), index=False)
print(len(C), "candidates; pass all four:", int(C.all4.sum()))

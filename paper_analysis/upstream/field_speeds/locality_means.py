"""Locality means of step frequency (locality_analysis.py v2) as separate tables for the field comparisons:
locality_means_sf_v2_crossers.csv and locality_means_sf_v2_footpath.csv (loc, mean, n)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402

L = pd.read_csv(INPUTS / "step_frequency/locality_means_v2.csv", index_col=0)
for measure, name in (("crossers", "crossers"), ("other", "footpath")):
    L.loc[measure, ["loc", "mean", "n"]].to_csv(remade(f"field/locality_means_sf_v2_{name}.csv"), index=False)

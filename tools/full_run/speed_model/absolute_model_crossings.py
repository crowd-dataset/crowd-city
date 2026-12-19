"""Crossing speeds of the speed model without segment-relative inputs, for every crossing with a reliable speed.

Reads INPUTS/crossings/reliable_crossings.csv.gz, OUTPUT/speed_model/features.csv.gz (absolute_model_features.py) and
OUTPUT/speed_model/absolute_model.json (fit_absolute_model.py); writes
OUTPUT/remade/crossings/reliable_crossings_absolute_model.csv.gz: segment, track, speed_production (recomputed from the
same features; equals the stored speed) and speed_absolute."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, OUTPUT, REPO, remade  # noqa: E402
sys.path.insert(0, str(REPO / "tools"))
import speed_estimation_harness as H  # noqa: E402


def main():
    comp = json.load(open(OUTPUT / "speed_model/absolute_model.json"))["components"]
    E = pd.read_csv(OUTPUT / "speed_model/features.csv.gz", dtype={"track": str}).drop_duplicates(["segment", "track"])
    R = pd.read_csv(INPUTS / "crossings/reliable_crossings.csv.gz", dtype={"track": str})
    m = R[["segment", "track", "speed"]].merge(E, on=["segment", "track"], how="left")
    m["speed_absolute"] = [H.component_prediction(types.SimpleNamespace(compensated_robust_speed_proxy_mps=v), comp)
                           if np.isfinite(v) else np.nan for v in m.proxy]
    d = (m.est - m.speed).abs()
    print("crossings", len(R), "with features", int(m.proxy.notna().sum()), "| production recomputed vs stored: max",
          d.max())
    out = m[["segment", "track"]].assign(speed_production=m.est.round(7), speed_absolute=m.speed_absolute.round(7))
    out.to_csv(remade("crossings/reliable_crossings_absolute_model.csv.gz"), index=False)
    print("r of the two models over crossings", np.corrcoef(m.speed, m.speed_absolute)[0, 1])


if __name__ == "__main__":
    main()

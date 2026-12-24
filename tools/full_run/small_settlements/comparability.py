"""Comparability of the box-only groups with the groups of the main analysis, on the main sample only
(docs/protocol_small_settlements.md, "Checks before any outcome", 3).

    python -m tools.full_run.small_settlements.comparability --box TABLE --tracks-v2 FILE --out FILE

For every locality with at least 50 valid tracks in both groups: mean step frequency of the box-only other walkers
(TABLE, sample "main", valid and not a box-rule crosser) and of the footpath walkers of the main analysis (stored
tracks_v2, crosser False). Writes the per-locality means and prints the Pearson correlation and the mean difference.
The protocol stops the analysis if the correlation is below 0.9.
"""
import argparse
import json

import numpy as np
import pandas as pd

MINIMUM = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", required=True)
    ap.add_argument("--tracks-v2", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    box = pd.read_csv(args.box, usecols=["sample", "locality_id", "valid", "box_rule_crosser", "step_frequency_hz"])
    box = box[(box["sample"] == "main") & box.valid & ~box.box_rule_crosser]
    v2 = pd.read_csv(args.tracks_v2, usecols=["loc", "crosser", "cad_hz"])
    v2 = v2[~v2.crosser.astype(bool)]
    a = box.groupby("locality_id").step_frequency_hz.agg(["mean", "size"]).add_prefix("box_")
    b = v2.groupby("loc").cad_hz.agg(["mean", "size"]).add_prefix("main_")
    b.index = b.index.astype(int)
    j = a.join(b, how="inner")
    j = j[(j.box_size >= MINIMUM) & (j.main_size >= MINIMUM)]
    j.to_csv(args.out, float_format="%.6g")
    r = float(np.corrcoef(j.box_mean, j.main_mean)[0, 1])
    diff = j.box_mean - j.main_mean
    result = {"localities": len(j), "pearson_r": round(r, 4), "mean_difference_hz": round(float(diff.mean()), 5),
              "mean_difference_pct": round(float((diff / j.main_mean).mean() * 100), 3),
              "sd_difference_hz": round(float(diff.std()), 5), "stop": bool(r < 0.9)}
    print(json.dumps(result))
    with open(args.out.replace(".csv", ".json"), "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()

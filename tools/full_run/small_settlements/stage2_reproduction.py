"""Check 1 of the second-stage protocol: the stage-2 run on main-sample segments against the stored crossings.

Compares WORK/_output/crossing_speed/crowd_crossing_speed_tracks.csv (picks of the road rule, speed status and speed
at the whole-number rate, as the main analysis's final pass wrote them) with the stored picks_name_rate.csv.gz and
picks.csv.gz (exact rate). Usage: python stage2_reproduction.py WORK STORED_CROSSINGS_DIR SEGMENTS_CSV OUT_JSON"""
import json
import sys

import pandas as pd

work, stored, segments, out = sys.argv[1:5]
segs = set(pd.read_csv(segments).stem)
new = pd.read_csv(f"{work}/_output/crossing_speed/crowd_crossing_speed_tracks.csv", dtype={"prediction_track_id": str})
new = new.rename(columns={"source_id": "segment", "prediction_track_id": "track"})
new["valid"] = (new.speed_status == "valid").astype(int)
new["speed"] = new.estimated_crossing_speed_mps.where(new.valid == 1)
R = {}
for tag in ("_name_rate", ""):
    old = pd.read_csv(f"{stored}/picks{tag}.csv.gz", dtype={"track": str})
    old = old[old.segment.isin(segs)]
    m = old.merge(new[["segment", "track", "valid", "speed"]], on=["segment", "track"], how="outer",
                  suffixes=("_stored", "_new"), indicator=True)
    both = m[m._merge == "both"]
    vv = both[(both.valid_stored == 1) & (both.valid_new == 1)]
    d = (vv.speed_P - vv.speed).abs()
    R[f"stored{tag or '_exact'}"] = {
        "stored_picks": int((m._merge != "right_only").sum()), "new_picks": int((m._merge != "left_only").sum()),
        "picked_in_both": int(len(both)), "stored_only": int((m._merge == "left_only").sum()),
        "new_only": int((m._merge == "right_only").sum()),
        "validity_same_share": float((both.valid_stored == both.valid_new).mean()) if len(both) else None,
        "valid_in_both": int(len(vv)), "speed_max_abs_diff": float(d.max()) if len(d) else None,
        "speed_share_within_0.01": float((d <= 0.01).mean()) if len(d) else None}
json.dump(R, open(out, "w"), indent=1)
print(json.dumps(R, indent=1))

"""Regression test of the box-only pass (docs/protocol_small_settlements.md, "Checks before any outcome", 1): the pass
on segments of the main sample against what the main analysis stored for the same segments.

    python -m tools.full_run.small_settlements.regression --run DIR --production DIR \
        --stored-ids FILE [--tracks-v2 FILE]

--run: output folder of box_pass run; --production: the main analysis's per-segment step-frequency results (one JSON
per segment with "cols" and "tracks"); --stored-ids: box-rule ids of the main analysis's checkpoints
(main_segments_stored_ids.json of box_pass main-segments); --tracks-v2: the stored table of valid tracks.
Prints (a) segments whose box-rule ids differ, (b) valid tracks and step frequencies compared under rule v2.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from utils.step_frequency import definitions
from utils.step_frequency.tracks import COLUMNS


def tid(x):
    try:
        return str(float(x))
    except (TypeError, ValueError):
        return str(x)


def table(rows, cols, stem):
    t = pd.DataFrame(rows, columns=cols)
    t = t[t.cls == "person"].copy()
    t["stem"], t["tid"] = stem, t.track.map(tid)
    valid, kept = definitions.validity(t, "v2")
    t["valid"] = valid & kept
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--production", required=True)
    ap.add_argument("--stored-ids", required=True)
    ap.add_argument("--tracks-v2")
    args = ap.parse_args()
    stored = json.loads(Path(args.stored_ids).read_text())
    ids_same, ids_diff, mine_all, prod_all, rates = 0, [], [], [], []
    for path in sorted((Path(args.run) / "segments").glob("*.json")):
        r = json.loads(path.read_text())
        stem = r["stem"]
        rates.append((stem, r["rate"], r["rate_source"]))
        if stem in stored:
            a, b = set(map(tid, r["box_rule_ids"])), set(map(tid, stored[stem]["ids"]))
            if a == b:
                ids_same += 1
            else:
                ids_diff.append((stem, len(a), len(b), len(a & b)))
        mine_all.append(table(r["tracks"], COLUMNS, stem))
        p = json.loads((Path(args.production) / f"{stem}.json").read_text())
        prod_all.append(table(p["tracks"], p["cols"], stem).assign(prod_rate=p["rate"],
                                                                   prod_rate_source=p["rate_source"]))
    mine, prod = pd.concat(mine_all), pd.concat(prod_all)
    print(f"(a) box-rule ids: {ids_same} segments identical, {len(ids_diff)} differ {ids_diff[:10]}")
    m = mine.merge(prod, on=["stem", "tid"], how="outer", suffixes=("", "_p"), indicator=True)
    print("person tracks >= 3 s or crossers: in both", int((m._merge == "both").sum()), "only this pass",
          int((m._merge == "left_only").sum()), "only stored", int((m._merge == "right_only").sum()))
    vm, vp = m.valid.fillna(False).astype(bool), m.valid_p.fillna(False).astype(bool)
    both = vm & vp
    d = (m.cad_v1 - m.cad_v1_p)[both].abs()
    print(f"(b) valid under v2: this pass {int(vm.sum())}, stored {int(vp.sum())}, both {int(both.sum())}, "
          f"valid in one only {int((vm != vp).sum())}; |difference of step frequency| max {d.max():.6f} Hz, "
          f"tracks with |difference| > 0.001 Hz: {int((d > 0.001).sum())}")
    if (vm != vp).any():
        cols = ["stem", "tid", "dur_s", "dur_s_p", "cad_v1", "cad_v1_p", "q_v1", "q_v1_p", "valid", "valid_p"]
        print(m.loc[vm != vp, cols].head(20).to_string())
    if args.tracks_v2:
        v2 = pd.read_csv(args.tracks_v2)
        v2 = v2[v2.stem.isin(set(mine.stem))].assign(tid=lambda x: x.track.map(tid))
        x = v2.merge(m[vm], on=["stem", "tid"], how="left")
        dd = (x.cad_hz - x.cad_v1).abs()
        print(f"stored tracks_v2 of these segments: {len(v2)}; reproduced as valid {int(x.cad_v1.notna().sum())}; "
              f"max |difference| {dd.max():.6f} Hz; > 0.001 Hz: {int((dd > 0.001).sum())}")
        cm = x.dropna(subset=["cad_v1"])
        crossers = (cm.rule_d_x if "rule_d_x" in cm else cm.rule_d) == 1
        mine_flag = cm.rule_d_y if "rule_d_y" in cm else cm.rule_d
        print(f"box-rule flag of these tracks: stored {int(crossers.sum())}; "
              f"agree with this pass {int((mine_flag == crossers.astype(int)).sum())} of {len(cm)}")
    r = pd.DataFrame(rates, columns=["stem", "rate", "source"])
    print("rate sources:", r.source.value_counts().to_dict())
    if both.any():
        ratio = (m.cad_v1 / m.cad_v1_p)[both]
        print(f"ratio of step frequency (this pass / stored): median {ratio.median():.5f}, "
              f"5th-95th percentile {ratio.quantile(0.05):.5f}-{ratio.quantile(0.95):.5f}, "
              f"exactly equal {int((d == 0).sum())} of {int(both.sum())}")


if __name__ == "__main__":
    main()

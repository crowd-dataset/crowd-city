"""Checks before the expansion run: a smoke test and a reproduction check, each a chunk run by expand_queue.sh.

    python expand_checks.py build --queue QUEUE_DIR --mapping MAPPING --small SMALL_RESULTS --out DIR
        SMOKE: about 10 short queue segments: new localities, re-cut neighbours of processed footage (tier 3), odd
        names (non-ASCII locality names, video ids starting with '-' or '_') and 2 tier-2 segments.
        REPRO: 6 short stage-2 segments with at least one valid road-rule pick, unchanged in the mapping, run again
        from freshly copied box files.
    python expand_checks.py compare --work REPRO_DIR --stored STAGE2_TRACKS_CSV --small1 SMALL1_WORK --out JSON
        Picks, validity and speeds of the REPRO run against the stage-2 run, and the box pass's per-segment results
        against stage 1. Only agreement figures are written, no speed summaries."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tools.full_run.small_settlements.stage2_mapping import restrict

SEGMENT_COLUMNS = ["stem", "sample", "set", "locality_id", "iso3", "video", "start", "duration_s", "channel",
                   "time_of_day", "upload_year"]


def write_chunk(d, seg, m, tier):
    d.mkdir(parents=True, exist_ok=True)
    seg[SEGMENT_COLUMNS].to_csv(d / "segments.csv.gz", index=False)
    if tier != 2:
        (d / "copy_list.txt").write_text("".join(f"{s}.csv\n" for s in seg.stem))
    wanted = {(v, int(a)) for v, a in zip(seg.video, seg.start)}
    rows = []
    for _, r in m[m.id.isin(set(seg.locality_id.astype(str)))].iterrows():
        x, n = restrict(r, wanted)
        if n:
            rows.append(x)
    pd.DataFrame(rows, columns=m.columns).to_csv(d / "mapping.csv", index=False)
    return sum(1 for _ in rows)


def build(a):
    q = pd.read_csv(Path(a.queue) / "queue_segments.csv.gz")
    m = pd.read_csv(a.mapping, dtype=str, keep_default_na=False)
    names = m.set_index(m.id.astype(int)).locality
    q["name"] = q.locality_id.map(names)
    short = q[(q.duration_s >= 60) & (q.duration_s <= 240)]
    rng = 20261224
    pick = []
    pick.append(short[(short.tier == 1)].sample(3, random_state=rng))
    old = pd.read_csv(Path(a.repo) / "results/full_run/small_settlements/traffic.csv.gz").segment
    old = set(old.str.rsplit("_", n=2).str[0])
    recut = short[(short.tier == 3) & short.video.isin(old)]
    pick.append(recut.sample(3, random_state=rng))
    odd = short[(short.tier != 2) & (~short.name.fillna("").map(str.isascii) | short.video.str[0].isin(["-", "_"]))]
    odd = odd[~odd.stem.isin(pd.concat(pick).stem)]
    pick.append(odd.sample(2, random_state=rng))
    s1 = pd.concat(pick)
    t2 = short[short.tier == 2].sample(2, random_state=rng)
    out = Path(a.out)
    smoke = pd.concat([s1, t2])
    # one chunk, two tiers: the tier-2 rows use the converted files of stage 1, the others are copied
    write_chunk(out / "chunks" / "SMOKE", s1, m, 1)
    write_chunk(out / "chunks" / "SMOKE2", t2, m, 2)
    smoke[SEGMENT_COLUMNS + ["tier", "name"]].to_csv(out / "smoke_segments.csv", index=False)

    st2 = pd.read_csv(Path(a.small) / "stage2/picks_stage2.csv.gz", usecols=["source_id", "speed_status"])
    nvalid = st2[st2.speed_status == "valid"].source_id.value_counts()
    allseg = pd.read_csv(Path(a.small) / "new_segments.csv.gz")
    allseg = allseg[allseg.stem.isin(nvalid.index) & allseg.duration_s.between(60, 300)]
    from tools.full_run.small_settlements.selection import segments_of
    cur = segments_of(pd.read_csv(a.mapping))
    j = allseg.merge(cur[["video", "start", "duration_s", "locality_id"]], on=["video", "start"],
                     suffixes=("", "_now"))
    j = j[np.isclose(j.duration_s, j.duration_s_now)].copy()
    j["locality_id"] = j.locality_id_now
    r = j.sample(6, random_state=rng)
    write_chunk(out / "chunks" / "REPRO", r, m, 1)
    r[SEGMENT_COLUMNS].to_csv(out / "repro_segments.csv", index=False)
    pd.DataFrame([{"chunk": "SMOKE", "tier": 1}, {"chunk": "SMOKE2", "tier": 2}, {"chunk": "REPRO", "tier": 1}]
                 ).to_csv(out / "chunks.csv", index=False)
    print(smoke[["stem", "tier", "locality_id", "name", "duration_s"]].to_string(index=False))
    print(r[["stem", "locality_id", "duration_s"]].to_string(index=False))


def compare(a):
    work = Path(a.work)
    segs = set(pd.read_csv(work / "segments.csv.gz").stem)
    cols = ["source_id", "prediction_track_id", "speed_status", "estimated_crossing_speed_mps"]
    new = pd.read_csv(work / "run/_output/crossing_speed/crowd_crossing_speed_tracks.csv", usecols=cols,
                      dtype={"prediction_track_id": str})
    old = pd.read_csv(a.stored, usecols=cols, dtype={"prediction_track_id": str})
    old = old[old.source_id.isin(segs)]
    j = old.merge(new, on=["source_id", "prediction_track_id"], how="outer", suffixes=("_old", "_new"), indicator=True)
    both = j[j._merge == "both"]
    vv = both[(both.speed_status_old == "valid") & (both.speed_status_new == "valid")]
    d = (vv.estimated_crossing_speed_mps_old - vv.estimated_crossing_speed_mps_new).abs()
    R = {"segments": len(segs), "picks_stage2": int((j._merge != "right_only").sum()),
         "picks_new": int((j._merge != "left_only").sum()), "picks_in_both": int(len(both)),
         "status_same_share": float((both.speed_status_old == both.speed_status_new).mean()) if len(both) else None,
         "valid_in_both": int(len(vv)), "speed_max_abs_diff": float(d.max()) if len(d) else None}
    same = diff = missing = 0
    for stem in segs:
        p_new, p_old = work / "box/segments" / f"{stem}.json", Path(a.small1) / "new/segments" / f"{stem}.json"
        if not (p_new.exists() and p_old.exists()):
            missing += 1
            continue
        x, y = json.loads(p_new.read_text()), json.loads(p_old.read_text())
        for k in ("seconds", "time_s", "elapsed"):
            x.pop(k, None)
            y.pop(k, None)
        if x == y:
            same += 1
        else:
            diff += 1
    R["box_pass_segments_identical_to_stage1"] = same
    R["box_pass_segments_different"] = diff
    R["box_pass_segments_missing"] = missing
    Path(a.out).write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for k in ("--queue", "--mapping", "--small", "--out", "--repo"):
        b.add_argument(k, required=True)
    c = sub.add_parser("compare")
    for k in ("--work", "--stored", "--small1", "--out"):
        c.add_argument(k, required=True)
    args = ap.parse_args()
    {"build": build, "compare": compare}[args.cmd](args)
    sys.exit(0)

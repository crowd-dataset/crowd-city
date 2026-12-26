"""Queue of the expansion run (more localities and hours): tiers, chunks and a restricted mapping per chunk.

Footage counts only: no speed or step frequency is read. CROWD re-cuts videos, so footage is compared with what was
processed by overlap in time on the same video, never by start time alone.

Tiers (in this order):
  1  car segments with a box file in localities of the mapping with no processed footage;
  2  crossing speed for the localities of the small-settlement extension with S of 50,000 or more, which have only
     step frequency (box files already converted on the run machine); only segments whose video, start and end are
     unchanged in the mapping;
  3  more car segments with a box file for localities that already have processed footage; localities with fewer
     than 50 valid crossings first.
Tiers 1 and 3: segments with under 10 % overlap with processed footage, drawn in a random order (seed 42) and kept
while the locality's processed plus added footage stays within 200 h. Chunks hold whole localities (about 150 h).

Usage: python expand_plan.py --mapping MAPPING --bbox-listing LISTING.txt.gz --repo REPO --small SMALL_RESULTS
    --out DIR
(REPO: crowd-city checkout with results/full_run; SMALL_RESULTS: the small-settlement folder with new_segments.csv.gz,
selection/localities.csv.gz and stage2/stage2_all_segments.csv.gz)."""
import argparse
import collections
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.full_run.small_settlements.selection import segments_of
from tools.full_run.small_settlements.stage2_mapping import restrict

CAP_H, CLEAN, TARGET_H, SEED = 200.0, 0.10, 150.0, 42
SEGMENT_COLUMNS = ["stem", "sample", "set", "locality_id", "iso3", "video", "start", "duration_s", "channel",
                   "time_of_day", "upload_year"]


def intervals(stems, durations):
    iv = collections.defaultdict(list)
    for s, x in zip(stems, durations):
        v, a, _ = s.rsplit("_", 2)
        iv[v].append((int(a), int(a) + float(x)))
    return iv


def overlap(iv, video, a, b):
    return min(b - a, sum(max(0.0, min(b, e) - max(a, s)) for s, e in iv.get(video, ())))


def chunks_of(seg, tier, order):
    """Whole localities in the given order, packed into chunks of about TARGET_H hours."""
    hours = seg.groupby("locality_id").duration_s.sum() / 3600
    out, cur, h, k = {}, [], 0.0, 1
    for loc in order:
        if cur and h + hours[loc] > TARGET_H * 1.25:
            out.update({x: f"T{tier}_{k:02d}" for x in cur})
            k += 1
            cur, h = [], 0.0
        cur.append(loc)
        h += hours[loc]
        if h >= TARGET_H:
            out.update({x: f"T{tier}_{k:02d}" for x in cur})
            k += 1
            cur, h = [], 0.0
    if cur:
        out.update({x: f"T{tier}_{k:02d}" for x in cur})
    return seg.locality_id.map(out)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--mapping", "--bbox-listing", "--repo", "--small", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    R, S = Path(args.repo) / "results/full_run", Path(args.small)
    m = pd.read_csv(args.mapping, dtype=str, keep_default_na=False)
    seg = segments_of(pd.read_csv(args.mapping)).merge(
        pd.read_csv(args.mapping)[["id", "iso3", "country"]].rename(columns={"id": "locality_id"}), on="locality_id")
    seg["end"] = seg.start + seg.duration_s
    car = seg[seg.vehicle_type == 0].copy()
    box = {}
    with gzip.open(args.bbox_listing, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.endswith(".csv"):
                v, a, f = line[:-4].rsplit("_", 2)
                box[(v, int(a))] = f"{v}_{a}_{f}"
    car["stem"] = [box.get((v, a), "") for v, a in zip(car.video, car.start)]

    # processed footage: every segment of the box pass (main sample and the small-settlement extension)
    t = pd.read_csv(R / "small_settlements/traffic.csv.gz")
    iv = intervals(t.segment, t.duration_s)
    car["overlap_s"] = [overlap(iv, v, a, b) for v, a, b in zip(car.video, car.start, car.end)]
    had = car.groupby("locality_id").overlap_s.sum() / 3600
    clean = car[(car.overlap_s < CLEAN * car.duration_s) & (car.stem != "")]
    b = clean.sample(frac=1, random_state=SEED).copy()
    b["cum_h"] = b.groupby("locality_id").duration_s.cumsum() / 3600
    b["had_h"] = b.locality_id.map(had).fillna(0.0)
    useful = b[b.cum_h + b.had_h <= CAP_H].copy()

    # valid crossings per locality of this mapping (counts only), by overlap of the crossing's segment
    cur = collections.defaultdict(list)
    for v, a, e, loc in zip(car.video, car.start, car.end, car.locality_id):
        cur[v].append((a, e, loc))

    def loc_of(stem):
        v, a, _ = stem.rsplit("_", 2)
        a = int(a)
        for s, e, loc in cur.get(v, ()):
            if s <= a + 1 < e or s <= a < e:
                return loc
        return -1
    main_x = pd.read_csv(R / "crossings/reliable_crossings.csv.gz", usecols=["segment"])
    st2_x = pd.read_csv(R / "small_settlements/crossings.csv.gz", usecols=["segment"])
    xs = pd.concat([main_x.segment, st2_x.segment]).value_counts()
    xloc = collections.Counter()
    for stem, n in xs.items():
        xloc[loc_of(stem)] += int(n)
    crossings = pd.Series(xloc)

    rng = np.random.default_rng(SEED)
    t1 = useful[useful.had_h == 0].copy()
    t3 = useful[useful.had_h > 0].copy()
    t1_order = list(rng.permutation(sorted(t1.locality_id.unique())))
    t3_locs = sorted(t3.locality_id.unique())
    t3_perm = list(rng.permutation(t3_locs))
    t3_order = ([x for x in t3_perm if crossings.get(x, 0) < 50] + [x for x in t3_perm if crossings.get(x, 0) >= 50])

    # tier 2: extension segments without crossing speed in localities of S >= 50,000, unchanged in this mapping
    ns = pd.read_csv(S / "new_segments.csv.gz")
    done2 = set(pd.read_csv(S / "stage2/stage2_all_segments.csv.gz").stem)
    loc_old = pd.read_csv(S / "selection/localities.csv.gz")[["id", "size_S"]]
    t2 = ns[~ns.stem.isin(done2)].merge(loc_old, left_on="locality_id", right_on="id", how="left")
    t2_all = t2[t2.size_S >= 5e4]
    exact = car.set_index(["video", "start"])
    keyed = t2_all.set_index(["video", "start"])
    same = keyed.index.isin(exact.index)
    t2k = t2_all[same].copy()
    now = exact.loc[list(zip(t2k.video, t2k.start))]
    t2k["locality_id_old"] = t2k.locality_id.values
    t2k["locality_id"] = now.locality_id.values
    t2k = t2k[np.isclose(now.duration_s.values, t2k.duration_s.values)].copy()
    t2k = t2k.drop(columns=["iso3", "channel", "time_of_day", "upload_year"]).merge(
        car[["video", "start", "iso3", "country", "channel", "time_of_day", "upload_year"]], on=["video", "start"])
    t2_order = list(rng.permutation(sorted(t2k.locality_id.unique())))

    t1["tier"], t2k["tier"], t3["tier"] = 1, 2, 3
    t1["chunk"] = chunks_of(t1, 1, t1_order)
    t2k["chunk"] = chunks_of(t2k, 2, t2_order)
    t3["chunk"] = chunks_of(t3, 3, t3_order)
    for d in (t1, t2k, t3):
        d["sample"], d["set"] = "expansion", d.tier.map({1: "new_locality", 2: "speed_only", 3: "more_footage"})
    q = pd.concat([t1, t2k, t3], ignore_index=True)
    q["crossings_before"] = q.locality_id.map(crossings).fillna(0).astype(int)
    keep = SEGMENT_COLUMNS + ["tier", "chunk", "country", "crossings_before", "locality_id_old"]
    q = q.reindex(columns=keep)
    q.to_csv(out / "queue_segments.csv.gz", index=False)

    rows = []
    for name, c in q.groupby("chunk", sort=False):
        d = out / "chunks" / name
        d.mkdir(exist_ok=True)
        c[SEGMENT_COLUMNS].to_csv(d / "segments.csv.gz", index=False)
        if int(c.tier.iloc[0]) != 2:
            (d / "copy_list.txt").write_text("".join(f"{s}.csv\n" for s in c.stem))
        wanted = {(v, int(a)) for v, a in zip(c.video, c.start)}
        rr = []
        for _, r in m[m.id.isin(set(c.locality_id.astype(str)))].iterrows():
            x, n = restrict(r, wanted)
            if n:
                rr.append(x)
        pd.DataFrame(rr, columns=m.columns).to_csv(d / "mapping.csv", index=False)
        rows.append({"chunk": name, "tier": int(c.tier.iloc[0]), "segments": len(c),
                     "hours": c.duration_s.sum() / 3600, "localities": c.locality_id.nunique(),
                     "countries": c.country.nunique(),
                     "localities_under_50_crossings": int(
                         (c.groupby("locality_id").crossings_before.first() < 50).sum())})
    ch = pd.DataFrame(rows)
    ch["order"] = ch.tier * 1000 + ch.chunk.str[3:].astype(int)
    ch = ch.sort_values("order").drop(columns="order")
    ch.to_csv(out / "chunks.csv", index=False, float_format="%.2f")
    summary = {"mapping_localities": int(m.shape[0]), "car_segments": int(len(car)),
               "processed_hours_by_overlap": round(car.overlap_s.sum() / 3600, 1),
               "tier2_candidates": {"segments": int(len(t2_all)), "hours": round(t2_all.duration_s.sum() / 3600, 1),
                                    "unchanged_in_mapping": int(len(t2k)),
                                    "left_out_changed_or_gone": int(len(t2_all) - len(t2k))}}
    for k, d in q.groupby("tier"):
        summary[f"tier{k}"] = {"segments": int(len(d)), "hours": round(d.duration_s.sum() / 3600, 1),
                               "localities": int(d.locality_id.nunique()), "countries": int(d.country.nunique()),
                               "chunks": int(d.chunk.nunique())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(ch.to_string(index=False))


if __name__ == "__main__":
    main()

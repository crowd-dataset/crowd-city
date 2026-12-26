"""Queue of one further round of the expansion run (docs/protocol_expansion.md, continuation points 7 and 9): CROWD
footage added since the earlier rounds, with the selection rule of expand_plan.py and tier 2 dropped.

Footage counts only: no speed or step frequency is read (the order of localities uses counts of valid crossings).
CROWD re-cuts videos and renumbers localities, so footage is compared with what was processed or queued by overlap in
time on the same video, never by start time or locality id.

Processed or queued footage: every segment of the box pass of the earlier analyses (results/full_run/
small_settlements/traffic.csv.gz), every planned segment of tiers 1 and 3 of the first expansion run and every
planned segment of the earlier rounds (their queue_segments.csv.gz, whether run or left out).
Selection (as expand_plan.py): car segments with a box file in the listing, under 10 % overlap with processed or
queued footage, drawn in a random order (seed 42) and kept while the locality's processed plus added footage stays
within 200 h. Tier 1: localities without processed footage (in a random order, seed 42); tier 3: the others, those
with fewer than 50 valid crossings first. Chunks hold whole localities (about 150 h), named R<round>_T<tier>_<k>.

Usage:
  python -m tools.full_run.small_settlements.expand_round --round 2 --mapping MAPPING.csv --mapping-commit SHA \
      --bbox-listing LISTING.txt.gz --video-listing VIDEOS.tsv --repo REPO --earlier BASE[,BASE...] --out DIR
BASE: the first run's folder (queue_segments.csv.gz with tiers; chunks/<name>/run for the crossing counts) and the
earlier rounds' folders. Writes DIR/queue_segments.csv.gz, chunks.csv, chunks/<name>/{segments.csv.gz, mapping.csv,
copy_list.txt}, summary.json (counts, hours ready) and provenance.json (mapping commit, sha256 of the inputs)."""
import argparse
import collections
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tools.full_run.small_settlements.expand_plan import CAP_H, CLEAN, SEED, SEGMENT_COLUMNS, chunks_of, intervals, \
    overlap
from tools.full_run.small_settlements.selection import segments_of
from tools.full_run.small_settlements.stage2_mapping import restrict


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def car_segments(mapping_csv, listing):
    """Car segments of the mapping with the stem of their box file ('' if none in the listing)."""
    mp = pd.read_csv(mapping_csv)
    seg = segments_of(mp).merge(mp[["id", "iso3", "country"]].rename(columns={"id": "locality_id"}), on="locality_id")
    car = seg[seg.vehicle_type == 0].copy()
    car["end"] = car.start + car.duration_s
    box = {}
    with gzip.open(listing, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.endswith(".csv"):
                v, a, f = line[:-4].rsplit("_", 2)
                box[(v, int(a))] = f"{v}_{a}_{f}"
    car["stem"] = [box.get((v, a), "") for v, a in zip(car.video, car.start)]
    return car


def earlier_queues(bases):
    """Planned segments of the earlier runs (tier 2 of the first run left out: it re-used processed footage)."""
    out = []
    for b in bases:
        q = pd.read_csv(Path(b) / "queue_segments.csv.gz", usecols=["stem", "duration_s", "tier"])
        out.append(q[q.tier != 2])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["stem", "duration_s", "tier"])


def crossing_counts(repo, bases, car):
    """Valid crossings so far per locality of this mapping (counts only), placed by the crossing segment's video and
    start: earlier analyses (reliable crossings, second stage) and the finished chunks of the earlier runs."""
    R = Path(repo) / "results/full_run"
    stems = [pd.read_csv(R / "crossings/reliable_crossings.csv.gz", usecols=["segment"]).segment,
             pd.read_csv(R / "small_settlements/crossings.csv.gz", usecols=["segment"]).segment]
    for b in bases:
        for f in sorted(Path(b).glob("chunks/*/run/_output/crossing_speed/crowd_crossing_speed_tracks.csv")):
            if (f.parents[3] / "DONE").exists():
                t = pd.read_csv(f, usecols=["source_id", "speed_status"])
                stems.append(t[t.speed_status == "valid"].source_id)
    xs = pd.concat(stems).value_counts()
    cur = collections.defaultdict(list)
    for v, a, e, loc in zip(car.video, car.start, car.end, car.locality_id):
        cur[v].append((a, e, loc))
    counts = collections.Counter()
    for stem, n in xs.items():
        v, a, _ = str(stem).rsplit("_", 2)
        a = int(a)
        loc = next((x for s, e, x in cur.get(v, ()) if s <= a + 1 < e or s <= a < e), -1)
        counts[loc] += int(n)
    return pd.Series(counts, dtype=float)


def plan(car, processed, crossings, round_no):
    """The round's segments with tier and chunk (selection rule of expand_plan.py, tier 2 dropped)."""
    iv = intervals(processed.stem, processed.duration_s)
    car = car.copy()
    car["overlap_s"] = [overlap(iv, v, a, b) for v, a, b in zip(car.video, car.start, car.end)]
    had = car.groupby("locality_id").overlap_s.sum() / 3600
    clean = car[(car.overlap_s < CLEAN * car.duration_s) & (car.stem != "")]
    b = clean.sample(frac=1, random_state=SEED).copy()
    b["cum_h"] = b.groupby("locality_id").duration_s.cumsum() / 3600
    b["had_h"] = b.locality_id.map(had).fillna(0.0)
    useful = b[b.cum_h + b.had_h <= CAP_H].copy()
    rng = np.random.default_rng(SEED)
    t1, t3 = useful[useful.had_h == 0].copy(), useful[useful.had_h > 0].copy()
    t1_order = list(rng.permutation(sorted(t1.locality_id.unique())))
    t3_perm = list(rng.permutation(sorted(t3.locality_id.unique())))
    t3_order = [x for x in t3_perm if crossings.get(x, 0) < 50] + [x for x in t3_perm if crossings.get(x, 0) >= 50]
    t1["tier"], t3["tier"] = 1, 3
    parts = []
    for d, tier, order in ((t1, 1, t1_order), (t3, 3, t3_order)):
        if len(d):
            d["chunk"] = f"R{round_no:02d}_" + chunks_of(d, tier, order)
            parts.append(d)
    q = pd.concat(parts, ignore_index=True) if parts else useful.iloc[0:0].assign(tier=0, chunk="")
    q["sample"], q["set"] = "expansion", q.tier.map({1: "new_locality", 3: "more_footage"})
    q["crossings_before"] = q.locality_id.map(crossings).fillna(0).astype(int)
    stats = {"car_segments": int(len(car)),
             "processed_or_queued_hours_by_overlap": round(car.overlap_s.sum() / 3600, 1),
             "clean_with_box_file": {"segments": int(len(clean)), "hours": round(clean.duration_s.sum() / 3600, 1)},
             "clean_without_box_file_below_cap": {
                 "segments": int(((car.overlap_s < CLEAN * car.duration_s) & (car.stem == "") &
                                  (car.locality_id.map(had).fillna(0) < CAP_H)).sum()),
                 "hours": round(car[(car.overlap_s < CLEAN * car.duration_s) & (car.stem == "") &
                                    (car.locality_id.map(had).fillna(0) < CAP_H)].duration_s.sum() / 3600, 1)},
             "over_cap_hours": round(b[b.cum_h + b.had_h > CAP_H].duration_s.sum() / 3600, 1)}
    return q, stats


def write(q, m, out, stats, provenance):
    out = Path(out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    keep = SEGMENT_COLUMNS + ["tier", "chunk", "country", "crossings_before"]
    q = q.reindex(columns=keep)
    q.to_csv(out / "queue_segments.csv.gz", index=False)
    rows = []
    for name, c in q.groupby("chunk", sort=False):
        d = out / "chunks" / name
        d.mkdir(exist_ok=True)
        c[SEGMENT_COLUMNS].to_csv(d / "segments.csv.gz", index=False)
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
                     "localities_under_50_crossings": int((c.groupby("locality_id").crossings_before.first()
                                                           < 50).sum())})
    ch = pd.DataFrame(rows, columns=["chunk", "tier", "segments", "hours", "localities", "countries",
                                     "localities_under_50_crossings"])
    if len(ch):
        ch["order"] = ch.tier * 1000 + ch.chunk.str.rsplit("_", n=1).str[1].astype(int)
        ch = ch.sort_values("order").drop(columns="order")
    ch.to_csv(out / "chunks.csv", index=False, float_format="%.2f")
    summary = dict(stats)
    summary["round"] = {"segments": int(len(q)), "hours": round(float(q.duration_s.sum() / 3600), 1),
                        "localities": int(q.locality_id.nunique()), "countries": int(q.country.nunique()),
                        "new_localities": int(q[q.tier == 1].locality_id.nunique()), "chunks": int(len(ch))}
    for k, d in q.groupby("tier"):
        summary[f"tier{k}"] = {"segments": int(len(d)), "hours": round(d.duration_s.sum() / 3600, 1),
                               "localities": int(d.locality_id.nunique()), "countries": int(d.country.nunique()),
                               "chunks": int(d.chunk.nunique())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1))
    return summary, ch


def main():
    ap = argparse.ArgumentParser()
    for a in ("--round", "--mapping", "--mapping-commit", "--bbox-listing", "--video-listing", "--repo", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--earlier", default="", help="comma-separated earlier run folders")
    a = ap.parse_args()
    bases = [b for b in a.earlier.split(",") if b]
    car = car_segments(a.mapping, a.bbox_listing)
    t = pd.read_csv(Path(a.repo) / "results/full_run/small_settlements/traffic.csv.gz",
                    usecols=["segment", "duration_s"]).rename(columns={"segment": "stem"})
    processed = pd.concat([t, earlier_queues(bases)[["stem", "duration_s"]]], ignore_index=True)
    crossings = crossing_counts(a.repo, bases, car)
    q, stats = plan(car, processed, crossings, int(a.round))
    m = pd.read_csv(a.mapping, dtype=str, keep_default_na=False)
    prov = {"round": int(a.round), "planned": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "mapping_commit": a.mapping_commit, "earlier": bases,
            "files": {k: {"file": Path(p).name, "sha256": sha256(p)} for k, p in
                      (("mapping", a.mapping), ("bbox_listing", a.bbox_listing), ("video_listing", a.video_listing))}}
    summary, ch = write(q, m, a.out, stats, prov)
    print(json.dumps(summary["round"]))
    print(ch.to_string(index=False))


if __name__ == "__main__":
    main()

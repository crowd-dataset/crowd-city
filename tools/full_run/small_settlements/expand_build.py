"""Tables of the expansion run (docs/protocol_expansion.md) from its finished chunks, in the form that
tools/store_full_run.py stores and analysis.py reads (results/full_run/expansion/).

Only chunks finished at the cut-off enter (their DONE time); a chunk not finished then is left out whole. Per chunk:
step frequency at the exact frame rate with validity rule v2 (tools/full_run/step_frequency/track_features.py on the
chunk's detections, checkpoints and surface labels, unchanged), crossings with a valid speed (production model from
the run, absolute model from its stored components), and for tiers 1 and 3 the box-file step frequency of all walkers
(the box pass, whole-number rate). Writes OUT/expansion/:
  localities.csv.gz        every locality of the current mapping: id, iso3, continent, listed population, urban-centre
                           match and population, settlement size S (same rule as the main analysis)
  segments.csv.gz          the added segments: tier, chunk, locality, video, start, length, channel, time of day,
                           upload year, hours of the segment's drive, seconds overlapping earlier processed footage,
                           box file converted (has_detections)
  earlier_segments.csv.gz  every segment of the earlier analyses: its locality then and the current locality its
                           footage lies in (largest overlap in time on the same video; empty if none)
  crossings.csv.gz         added crossings with a valid speed: segment, track, exact frame rate, production speed,
                           speed of the absolute model
  tracks_v2.csv.gz         added valid step-frequency readings at the exact rate (columns of
                           step_frequency/tracks_v2.csv.gz; crosser = box rule or road rule)
  box_segments.csv.gz, valid_tracks.csv.gz   box files of tiers 1 and 3: as small_settlements/segments.csv.gz and
                           valid_tracks.csv.gz
  traffic.csv.gz           motor traffic of every added segment from its converted box file
                           (tools/full_run/small_settlements/traffic.py, unchanged; columns of
                           small_settlements/traffic.csv.gz)
  worldpop_radius.csv.gz   WorldPop 2020 population within 2, 5 and 10 km of every current locality that holds added
                           or earlier footage (tools/full_run/population_income/worldpop_radius.py, unchanged, on the
                           stored mosaic, sha256 checked; run with uv and rasterio)
  build.json               chunks used, cut-off, counts, the failures of each chunk and the blinding state

The cut-off is required: without --cutoff the build refuses to run.

Several run folders (the first run and later rounds, comma-separated in --base, oldest first) are merged under one
cut-off: the newest run's mapping is the reference, every added segment of an older run is placed in the reference
locality holding most of its footage (video and time; none: its own locality as 20,000,000 + 1,000,000 x run index +
id, with its own place in localities.csv.gz); footage of a run that overlaps an older run's counts as processed
(overlap_s, left out by the analysis), and a segment with the same name as an older run's is dropped and counted.
With one folder the output is that of the first run alone.

Usage (on the run machine, from a copy of the repository):
  python -m tools.full_run.small_settlements.expand_build --base ~/crowd-city/expand1 --cutoff "2027-01-03 23:59" \
      --stored STORED_RESULTS --ucdb GHS_UCDB_GLOBE_R2024A.gpkg --absolute-model absolute_model.json --out OUT \
      [--raster ppp_2020_1km_Aggregated.tif]
STORED_RESULTS: a copy of results/full_run (earlier segments). Environment: WORKERS (track_features and traffic,
default 6); CROWD_REPO (CROWD timing helper)."""
import argparse
import ast
import collections
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from utils.city_size.measures import drives  # noqa: E402

MATCHED = ("contains", "nearest_within_10km")
WORLDPOP_SHA256 = "d98f9efd911ed4afed696dff9024b20a4e3ec5bf6c0e21f241a26725b7df0866"
RASTER = "~/crowd-city/worldpop/ppp_2020_1km_Aggregated.tif"
WORLDPOP_BOUNDS = (-180.001249265, -72.00041617728999, 179.99874929500004, 83.99958319871001)   # of that mosaic
GZ = {"method": "gzip", "mtime": 0}


def plist(text):
    return [x.strip() for x in str(text).strip("[]").split(",") if x.strip()]


def mapping_segments(m):
    """Every segment of the mapping (any vehicle): locality, video, start, end."""
    rows = []
    for r in m.itertuples():
        st, en = ast.literal_eval(r.start_time), ast.literal_eval(r.end_time)
        for i, v in enumerate(plist(r.videos)):
            for a, b in zip(st[i], en[i]):
                rows.append((int(r.id), v, float(a), float(b)))
    return pd.DataFrame(rows, columns=["locality_id", "video", "start", "end"])


def intervals(seg):
    iv = collections.defaultdict(list)
    for v, a, b, loc in zip(seg.video, seg.start, seg.end, seg.locality_id):
        iv[v].append((a, b, loc))
    return iv


def place_of(iv, video, a, b):
    """Current locality holding the most of [a, b) on this video (ties: smaller id), its overlap share."""
    best = {}
    for s, e, loc in iv.get(video, ()):
        o = max(0.0, min(b, e) - max(a, s))
        if o > 0:
            best[loc] = best.get(loc, 0.0) + o
    if not best:
        return None, 0.0
    loc = min(best, key=lambda k: (-best[k], k))
    return loc, best[loc] / max(b - a, 1e-9)


def overlap(iv, video, a, b):
    return min(b - a, sum(max(0.0, min(b, e) - max(a, s)) for s, e, _ in iv.get(video, ())))


def localities(m, ucdb):
    from utils.reference.urban_centres import match
    g = match(m[["id", "locality", "country", "lat", "lon"]].astype({"lat": float, "lon": float}), ucdb)
    g = g.rename(columns={c: c for c in g.columns})
    out = m[["id", "iso3", "continent", "population_locality"]].copy()
    out["id"] = out.id.astype(int)
    g["id"] = g.id.astype(int)
    out = out.merge(g[["id", "match", "ucdb_pop"]], on="id", how="left")
    out["population_locality"] = pd.to_numeric(out.population_locality, errors="coerce")
    out["ucdb_pop"] = pd.to_numeric(out.ucdb_pop, errors="coerce")
    out["S"] = np.where(out.match.isin(MATCHED), out.ucdb_pop, out.population_locality)
    out.loc[~(out.S > 0), "S"] = np.nan
    return out


def earlier_segments(stored, iv):
    """Segments of the earlier analyses (box pass of main sample and added localities; crossings and step-frequency
    tables) with their place then and now."""
    t = pd.read_csv(stored / "small_settlements/traffic.csv.gz", usecols=["segment", "locality_id", "duration_s"])
    rows = {s: (int(loc), float(d)) for s, loc, d in zip(t.segment, t.locality_id, t.duration_s)}
    extra = []
    for f, sc, lc in (("crossings/reliable_crossings.csv.gz", "segment", "locality_id"),
                      ("step_frequency/tracks_v2.csv.gz", "stem", "loc")):
        x = pd.read_csv(stored / f, usecols=[sc, lc]).dropna().drop_duplicates(sc)
        extra += [(s, int(loc)) for s, loc in zip(x[sc], x[lc]) if s not in rows]
    for s, loc in extra:
        rows[s] = (loc, 1.0)          # not in the box pass: placed by its first second
    out = []
    for s, (old, d) in rows.items():
        v, a, _ = s.rsplit("_", 2)
        loc, share = place_of(iv, v, float(a), float(a) + d)
        out.append((s, old, loc, round(share, 4)))
    e = pd.DataFrame(out, columns=["segment", "old_locality_id", "locality_id", "overlap_share"])
    e["locality_id"] = e.locality_id.astype("Int64")
    return e.sort_values("segment")


def step_frequency_v2(C, code, workers):
    """track_features.py on the chunk (layout of a run folder); returns its tracks_v2 table."""
    L = C / "runL"
    out = C / "sf_out"
    table = out / "remade/step_frequency/tracks_v2.csv.gz"
    if table.exists():
        return pd.read_csv(table, dtype={"track": str})
    L.mkdir(exist_ok=True)
    (L / "surface_labels").mkdir(exist_ok=True)
    ck = sorted((C / "run/checkpoints").iterdir())
    for name, target in (("checkpoints", ck[0]), ("detections", C / "pq/bbox"),
                         ("surface_labels/manifest", C / "run/seg/manifest")):
        p = L / name
        if not p.exists():
            p.symlink_to(target)
    (L / "left_out_stems.json").write_text("[]")
    env = dict(os.environ, CROWD_FULL_RUN=str(L), CROWD_FULL_RUN_OUTPUT=str(out), WORKERS=str(workers))
    r = subprocess.run(["nice", "-n", "19", sys.executable, "tools/full_run/step_frequency/track_features.py"],
                       cwd=code, env=env, capture_output=True, text=True)
    (C / "sf.log").write_text(r.stdout[-20000:] + r.stderr[-20000:])
    if r.returncode != 0:
        raise SystemExit(f"track_features failed in {C} (see {C / 'sf.log'})")
    return pd.read_csv(table, dtype={"track": str})


def traffic_table(S, chunk_dir, workers):
    """Vehicles per minute of every added segment from its converted box file (traffic.py, unchanged)."""
    from multiprocessing import Pool
    from tools.full_run.small_settlements import traffic
    jobs = [(r.segment, "added", int(r.locality_id), float(r.duration_s), [str(chunk_dir[r.chunk] / "pq/bbox")])
            for r in S.itertuples()]
    with Pool(workers) as pool:
        rows = list(pool.imap_unordered(traffic.count, jobs, chunksize=4))
    return pd.DataFrame(rows, columns=traffic.COLUMNS).sort_values("segment")


def worldpop(m, ids, raster, out):
    """WorldPop population around the given localities of the mapping (worldpop_radius.py, unchanged)."""
    import hashlib
    h = hashlib.sha256()
    with open(raster, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != WORLDPOP_SHA256:
        raise SystemExit(f"{raster}: sha256 {h.hexdigest()} is not the stored mosaic's {WORLDPOP_SHA256}")
    pts = m[m.id.astype(int).isin(ids)][["id", "lat", "lon"]].copy()
    lat, lon = pd.to_numeric(pts.lat, errors="coerce"), pd.to_numeric(pts.lon, errors="coerce")
    left, bottom, right, top = WORLDPOP_BOUNDS
    inside = lat.between(bottom, top) & lon.between(left, right)
    outside = pts[~inside].id.astype(int).tolist()        # no WorldPop value (e.g. Antarctica), counted in build.json
    pts = pts[inside]
    tmp = out.parent.parent / "worldpop_points.csv"
    pts.to_csv(tmp, index=False)
    raw = out.parent.parent / "worldpop_radius.csv"
    uv = os.environ.get("UV", str(Path("~/.local/bin/uv").expanduser()))
    subprocess.run([uv, "run", "--no-project", "--offline", "--with", "rasterio", "--with", "pandas", "--with",
                    "numpy", "python", str(REPO / "tools/full_run/population_income/worldpop_radius.py"),
                    str(raster), str(tmp), str(raw)], check=True)
    pd.read_csv(raw).sort_values("id").to_csv(out, index=False, compression=GZ)
    return outside


def base_mapping(base):
    """The mapping a run folder's chunks were planned on: mapping.csv (rounds) or the first run's pinned copy."""
    f = base / "mapping.csv" if (base / "mapping.csv").exists() else base / "mapping_e32f96dc.csv"
    return pd.read_csv(f, dtype=str, keep_default_na=False)


def base_commit(base):
    p = base / "provenance.json"
    return json.loads(p.read_text())["mapping_commit"][:8] if p.exists() else "e32f96dc"


def chunks_used(base, cutoff, only=None):
    plan = pd.read_csv(base / "chunks.csv")
    used, skipped = [], []
    for name in plan.chunk:
        done = base / "chunks" / name / "DONE"
        if only and name not in only:
            continue
        if done.exists() and pd.Timestamp(done.read_text().strip()) <= cutoff:
            used.append(name)
        else:
            skipped.append(name)
    return plan, used, skipped


def place_segments(s, iv_ref, offset):
    """Locality of the reference mapping holding most of each segment's footage (by video and time); segments in no
    locality of it keep their own locality as offset + id. Returns the new ids and the own ids kept."""
    ids, kept = [], set()
    for v, st, d, own in zip(s.video, s.start, s.duration_s, s.locality_id):
        loc, _ = place_of(iv_ref, v, float(st), float(st) + float(d))
        if loc is None:
            loc = offset + int(own)
            kept.add(int(own))
        ids.append(int(loc))
    return ids, kept


OWN_PLACE = 20_000_000      # + 1,000,000 x run index + id: added footage in no locality of the reference mapping


def main():
    ap = argparse.ArgumentParser()
    for k in ("--base", "--cutoff", "--stored", "--ucdb", "--absolute-model", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--raster", default=RASTER, help="WorldPop 2020 1 km mosaic (sha256 checked)")
    ap.add_argument("--code", default=None, help="code folder for track_features.py (default: BASE/code)")
    ap.add_argument("--chunks", default=None, help="comma-separated chunk names (tests only)")
    a = ap.parse_args()
    t0 = time.time()
    bases = [Path(b).expanduser() for b in a.base.split(",") if b]
    stored, out = Path(a.stored), Path(a.out) / "expansion"
    workers = int(os.environ.get("WORKERS", "6"))
    out.mkdir(parents=True, exist_ok=True)
    if not a.cutoff.strip():
        raise SystemExit("--cutoff is required (the protocol's data cut-off, e.g. \"2027-01-03 23:59\")")
    cutoff = pd.Timestamp(a.cutoff)
    only = a.chunks.split(",") if a.chunks else None
    # reference mapping: the newest run's (its locality ids are used for every added segment)
    m = base_mapping(bases[-1])
    iv_now = intervals(mapping_segments(m))
    t = pd.read_csv(stored / "small_settlements/traffic.csv.gz", usecols=["segment", "duration_s"])
    iv_then = collections.defaultdict(list)
    for s_, d in zip(t.segment, t.duration_s):
        v, st, _ = s_.rsplit("_", 2)
        iv_then[v].append((float(st), float(st) + float(d), 0))

    comp = json.loads(Path(a.absolute_model).read_text())["components"]
    import speed_estimation_harness as H
    segs, xs, tv, bs, vt, fails = [], [], [], [], [], {}
    used_all, skipped_all, chunk_dir, per_base, extra_rows = [], [], {}, [], []
    seen, duplicates = set(), 0
    for bi, base in enumerate(bases):
        plan, used, skipped = chunks_used(base, cutoff, only)
        used_all += used
        skipped_all += skipped
        code = Path(a.code or base / "code")
        mb = m if bi == len(bases) - 1 else base_mapping(base)
        hours = {v: h for v, (_, h) in drives(mb).items()}
        iv_base = []
        kept_base = set()
        for name in used:
            C = base / "chunks" / name
            chunk_dir[name] = C
            tier = int(plan.set_index("chunk").tier[name])
            s = pd.read_csv(C / "segments_run.csv.gz", dtype={"stem": str, "video": str, "channel": str})
            planned = len(pd.read_csv(C / "segments.csv.gz"))
            s["tier"], s["chunk"] = tier, name
            s["drive_hours"] = s.video.map(hours)
            s["overlap_s"] = [overlap(iv_then, v, float(st), float(st) + d) if tier != 2 else np.nan
                              for v, st, d in zip(s.video, s.start, s.duration_s)]
            s["has_detections"] = [(C / "pq/bbox" / f"{x}.parquet").exists() for x in s.stem]
            fails[name] = {"planned": planned, "run": len(s), "box_file_gone": planned - len(s),
                           "without_detections": int((~s.has_detections).sum()),
                           "box_pass_errors": len(list((C / "box/errors").glob("*.txt")))
                           if (C / "box/errors").exists() else 0}
            if len(bases) > 1:
                dup = s.stem.isin(seen)               # same video and start as an earlier run's segment
                duplicates += int(dup.sum())
                fails[name]["same_segment_as_earlier_run"] = int(dup.sum())
                s = s[~dup].copy()
                if bi != len(bases) - 1:
                    s["locality_id"], kept = place_segments(s, iv_now, OWN_PLACE + bi * 1_000_000)
                    kept_base |= kept
            iv_base += [(v, float(st), float(st) + float(d)) for v, st, d in zip(s.video, s.start, s.duration_s)]
            segs.append(s)
            c = pd.read_csv(C / "run/_output/crossing_speed/crowd_crossing_speed_tracks.csv",
                            usecols=["source_id", "prediction_track_id", "fps", "speed_status",
                                     "estimated_crossing_speed_mps", "compensated_robust_speed_proxy_mps"],
                            dtype={"prediction_track_id": str})
            c = c[(c.speed_status == "valid") & c.source_id.isin(set(s.stem))]
            absolute = [H.component_prediction(types.SimpleNamespace(compensated_robust_speed_proxy_mps=x), comp)
                        if np.isfinite(x) else np.nan for x in c.compensated_robust_speed_proxy_mps]
            xs.append(pd.DataFrame({"segment": c.source_id, "track": c.prediction_track_id, "fps": c.fps,
                                    "speed": c.estimated_crossing_speed_mps, "speed_absolute": np.round(absolute, 7)}))
            v2 = step_frequency_v2(C, code, workers)
            v2 = v2[v2.stem.isin(set(s.stem))]
            tv.append(v2[["stem", "loc", "track", "rule_d", "selected", "dur_s", "med_h", "cad_hz", "crosser"]])
            if tier != 2:
                b = pd.read_csv(C / "tracks_box.csv.gz", dtype={"segment": str, "video": str, "channel": str})
                b = b[b.segment.isin(set(s.stem))]
                if len(bases) > 1:
                    b["locality_id"] = b.segment.map(s.set_index("stem").locality_id)
                g = b.groupby("segment", sort=True)
                bs.append(g.agg(locality_id=("locality_id", "first"), channel=("channel", "first"),
                                time_of_day=("time_of_day", "first"), upload_year=("upload_year", "first"),
                                pedestrians_per_min=("pedestrians_per_min", "first"), person_tracks=("track", "size"),
                                riders=("rider", "sum")).reset_index())
                v = b[b.valid.astype(bool)]
                vt.append(pd.DataFrame({"segment": v.segment, "crosser": v.box_rule_crosser.astype(bool).astype(int),
                                        "median_box_height": v.median_box_height,
                                        "step_frequency_hz": v.step_frequency_hz}))
            print(f"{time.strftime('%T')} {name}: {len(s)} segments, {len(xs[-1])} crossings, "
                  f"{len(tv[-1])} v2 readings", flush=True)
        # later runs: footage overlapping this run's counts as processed (left out by the analysis), names as seen
        for v, st, en in iv_base:
            iv_then[v].append((st, en, 0))
        seen |= {x for s in segs for x in s.stem}
        if kept_base:
            r = mb[mb.id.astype(int).isin(kept_base)].copy()
            r["id"] = (r.id.astype(int) + OWN_PLACE + bi * 1_000_000).astype(str)
            extra_rows.append(r)
        per_base.append({"base": str(base), "mapping": base_commit(base), "chunks_used": used,
                         "chunks_left_out": skipped, "localities_kept_own_place": len(kept_base)})

    S = pd.concat(segs, ignore_index=True).rename(columns={"stem": "segment"})
    S = S[["segment", "tier", "chunk", "locality_id", "iso3", "video", "start", "duration_s", "channel",
           "time_of_day", "upload_year", "drive_hours", "overlap_s", "has_detections"]].sort_values("segment")
    S.to_csv(out / "segments.csv.gz", index=False, compression=GZ)
    pd.concat(xs).sort_values(["segment", "track"]).to_csv(out / "crossings.csv.gz", index=False, compression=GZ)
    pd.concat(tv).sort_values(["stem", "track"]).to_csv(out / "tracks_v2.csv.gz", index=False, compression=GZ)
    if bs:
        pd.concat(bs).sort_values("segment").to_csv(out / "box_segments.csv.gz", index=False, compression=GZ)
        pd.concat(vt).sort_values("segment").to_csv(out / "valid_tracks.csv.gz", index=False, compression=GZ)
    m_all = pd.concat([m] + extra_rows, ignore_index=True) if extra_rows else m
    localities(m_all, a.ucdb).to_csv(out / "localities.csv.gz", index=False, compression=GZ)
    earlier_segments(stored, iv_now).to_csv(out / "earlier_segments.csv.gz", index=False, compression=GZ)
    info = {"cutoff": a.cutoff, "mapping": f"CROWD {base_commit(bases[-1])}", "chunks_used": used_all,
            "chunks_left_out": skipped_all, "segments": int(len(S)),
            "hours": round(float(S.duration_s.sum() / 3600), 2),
            "failures": fails, "seconds": round(time.time() - t0)}
    if len(bases) > 1:
        info["runs"] = per_base
        info["same_segment_as_earlier_run"] = duplicates
    print(f"{time.strftime('%T')} traffic of {len(S)} segments", flush=True)
    tr = traffic_table(S, chunk_dir, workers)
    tr.to_csv(out / "traffic.csv.gz", index=False, compression=GZ)
    ids = set(S.locality_id) | set(pd.read_csv(out / "earlier_segments.csv.gz").locality_id.dropna().astype(int))
    print(f"{time.strftime('%T')} WorldPop around {len(ids)} localities", flush=True)
    outside = worldpop(m_all, ids, Path(a.raster).expanduser(), out / "worldpop_radius.csv.gz")
    done_times = {n: (chunk_dir[n] / "DONE").read_text().strip() for n in used_all}
    info["traffic"] = {"segments": int(len(tr)), "ok": int((tr.status == "ok").sum())}
    info["worldpop_localities"] = len(ids)
    info["worldpop_outside_mosaic"] = outside
    info["blinding"] = {
        "built": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "cutoff": a.cutoff,
        "chunks_used": len(used_all), "chunks_left_out": len(skipped_all),
        "last_chunk_finished": max(done_times.values()) if done_times else None, "chunk_finished": done_times,
        "state": "built blind: this build writes tables only and summarises no outcome by size, locality or country"}
    info["seconds"] = round(time.time() - t0)
    (out / "build.json").write_text(json.dumps(info, indent=1))
    for f in sorted(out.iterdir()):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")
    print(f"build: {len(used_all)} chunks, {len(S)} segments, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

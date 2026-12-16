"""Is a crosser walking with a companion? Rule fixed before any speed was looked at. The same function runs on the
dashcam detection files (this script) and on the Waymo box files (waymo_companion.py).

A frame of crosser c is "near" another person track o if both are present, the distance between box centres (pixels,
x scaled by AX, y by AY) <= CD x h (h = c's box height in the same units) and h_o / h_c in [1/CR, CR]. Companion if
one o is near in >= FRAC of c's frames and (if DIR) o's horizontal velocity over the shared near frames has c's sign
and at least half its magnitude. any_near_loose: some frame of c is near any o under the loose distance and ratio.

Dashcam run: reads the valid picks (the crossing-speed measure before the drive limit), RUN/detections/<stem>.parquet
and
RUN/checkpoints (time limit), as the pipeline (first_pass.py) does. A track id not among the joined tracks is looked up
among the raw ids, then in the unfiltered file (ids column). Usage: companion.py [--added]; --added takes the crossings
that gained a reliable speed at the exact frame rate (companions_added_picks.csv). companions.csv.gz is
companions_name_rate.csv.gz followed by the rows of companions_added.csv.gz.
Writes RUN/companions/stems/<stem>.json (restart-safe), then the table.
"""
from pathlib import Path
import glob
import json
import os
import pickle
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, RUN, remade  # noqa: E402

VARIANTS = {"primary": (0.70, 1.00, 1.25, True), "strict": (0.90, 0.75, 1.15, True),
            "loose": (0.50, 1.50, 1.43, False)}
LOOSE_CD, LOOSE_CR = 1.50, 1.43


def _slope(f, x):
    f = f - f.mean()
    d = (f ** 2).sum()
    return float((f * (x - x.mean())).sum() / d) if d > 0 else 0.0


def companion(d, crossers, ax, ay):
    """d: pandas with columns tid (str), f (frame), x, y, h (normalised); persons only, one row per (tid, f).
    Returns one dict per crosser found in d."""
    out = []
    d = d.sort_values(["tid", "f"])
    by = {t: (g.f.to_numpy(), g.x.to_numpy(float), g.y.to_numpy(float), g.h.to_numpy(float))
          for t, g in d.groupby("tid", sort=False)}
    span = {t: (v[0][0], v[0][-1]) for t, v in by.items()}
    for c in crossers:
        if c not in by:
            continue
        fc, xc, yc, hc0 = by[c]
        n = len(fc)
        rec = {"track": c, "frames": int(n), "others": 0, "any_near_loose": 0}
        best = {k: 0.0 for k in VARIANTS}
        comp = {k: 0 for k in VARIANTS}
        for t, (fo, xo, yo, ho) in by.items():
            if t == c or span[t][1] < fc[0] or span[t][0] > fc[-1]:
                continue
            _, ic, io = np.intersect1d(fc, fo, assume_unique=True, return_indices=True)
            if len(ic) == 0:
                continue
            rec["others"] += 1
            hc = hc0[ic] * ay
            dist = np.hypot((xc[ic] - xo[io]) * ax, (yc[ic] - yo[io]) * ay)
            ratio = ho[io] / hc0[ic]
            if np.any((dist <= LOOSE_CD * hc) & (ratio >= 1 / LOOSE_CR) & (ratio <= LOOSE_CR)):
                rec["any_near_loose"] = 1
            for k, (frac, cd, cr, need_dir) in VARIANTS.items():
                near = (dist <= cd * hc) & (ratio >= 1 / cr) & (ratio <= cr)
                share = near.sum() / n
                if share > best[k]:
                    best[k] = float(share)
                if share < frac or comp[k]:
                    continue
                ok = True
                if need_dir:
                    ff = fc[ic][near].astype(float)
                    if len(ff) < 3:
                        ok = False
                    else:
                        so, sc = _slope(ff, xo[io][near]), _slope(ff, xc[ic][near])
                        ok = so * sc > 0 and abs(so) >= 0.5 * abs(sc)
                if ok:
                    comp[k] = 1
        for k in VARIANTS:
            rec[f"comp_{k}"] = comp[k]
            rec[f"share_{k}"] = round(best[k], 4)
        out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ dashcam run
ADDED = "--added" in sys.argv
OUT = RUN / ("companions_added" if ADDED else "companions")


def load_checkpoints():
    ck = {}
    for p in sorted(glob.glob(f"{RUN}/checkpoints/batch_*.pickle")):
        for stem, e in pickle.load(open(p, "rb")).items():
            key = e.get("key") or (stem, None, None)
            ck[stem] = key[2]
    return ck


def one(args):
    stem, tracks, tv = args
    dst = f"{OUT}/stems/{stem}.json"
    if os.path.exists(dst):
        return stem, "skip"
    try:
        import polars as pl
        import utils.analytics.csv_parallel as csvp
        from utils.crossing.track_joining import join_track_pieces
        csvp._WORKER_MIN_CONFIDENCE = 0.7
        fps = float(stem.rsplit("_", 1)[1])
        d = csvp._read_confidence_filtered(f"{RUN}/detections/{stem}.parquet")
        if tv:
            d = csvp._limit_detection_duration(d, float(tv), fps)
        rows = []
        if d.height:
            def prep(z):
                z = z.filter(pl.col("yolo-id") == 0).to_pandas()
                return pd.DataFrame({"tid": z["unique-id"].astype(str), "f": z["frame-count"].astype(int),
                                     "x": z["x-center"].astype(float), "y": z["y-center"].astype(float),
                                     "h": z["height"].astype(float)}).drop_duplicates(["tid", "f"])

            rows = [dict(r, ids="joined") for r in companion(prep(join_track_pieces(d, fps)), sorted(tracks), 16.0,
                                                             9.0)]
            miss = sorted(set(tracks) - {r["track"] for r in rows})
            if miss:  # id not among the joined tracks: the raw tracker id (as the Waymo tracks)
                rows += [dict(r, ids="raw") for r in companion(prep(d), miss, 16.0, 9.0)]
            miss = sorted(set(tracks) - {r["track"] for r in rows})
            if miss:  # still missing (13 % in the test): the unfiltered file (no confidence or time limit), raw ids
                u = pl.read_parquet(f"{RUN}/detections/{stem}.parquet").drop_nulls(["unique-id", "frame-count"])
                u = u.with_columns(pl.col("unique-id").cast(pl.Float64).cast(pl.Int64),
                                   pl.col("yolo-id").cast(pl.Float64).cast(pl.Int64))
                rows += [dict(r, ids="raw_unfiltered") for r in companion(prep(u), miss, 16.0, 9.0)]
        found = {r["track"] for r in rows}
        for t in sorted(set(tracks) - found):
            rows.append({"track": t, "frames": 0})
        tmp = dst + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"stem": stem, "rows": rows}, f)
        os.replace(tmp, dst)
        return stem, "ok"
    except Exception:  # noqa: BLE001
        with open(f"{OUT}/errors/{stem}.txt", "w") as f:
            f.write(traceback.format_exc())
        return stem, "error"


def main():
    from multiprocessing import Pool
    os.makedirs(f"{OUT}/stems", exist_ok=True)
    os.makedirs(f"{OUT}/errors", exist_ok=True)
    for p in glob.glob(f"{OUT}/errors/*.txt"):
        os.remove(p)
    P = pd.read_csv(INPUTS / ("crossings/companions_added_picks.csv" if ADDED else "crossings/picks_name_rate.csv.gz"),
                    usecols=["segment", "track", "valid"], dtype={"track": str})
    P = P[P.valid == 1]
    tr = P.groupby("segment").track.apply(list).to_dict()
    ck = load_checkpoints()
    todo = [(s, t, ck.get(s)) for s, t in sorted(tr.items())]
    lim = int(os.environ.get("LIMIT", "0") or 0)
    if lim:
        todo = todo[:lim]
    print(f"start: stems {len(todo)}, P tracks {len(P)}, with checkpoint time {sum(x[2] is not None for x in todo)}",
          flush=True)
    t0, n, err = time.time(), 0, 0
    with Pool(int(os.environ.get("WORKERS", "7"))) as pool:
        for stem, st in pool.imap_unordered(one, todo, chunksize=4):
            n += 1
            err += st == "error"
            if n % 1000 == 0:
                print(f"{n}/{len(todo)} ({err} errors) {time.time() - t0:.0f} s", flush=True)
    rows = []
    for p in glob.glob(f"{OUT}/stems/*.json"):
        r = json.load(open(p))
        for x in r["rows"]:
            x["segment"] = r["stem"]
            rows.append(x)
    T = pd.DataFrame(rows)
    T.to_csv(remade("crossings/companions_added.csv.gz" if ADDED else "crossings/companions_name_rate.csv.gz"),
             index=False)
    print(f"done: rows {len(T)}, found {int((T.frames > 0).sum())}, errors {err}, "
          f"primary {int(T.get('comp_primary', pd.Series(dtype=float)).fillna(0).sum())}, {time.time() - t0:.0f} s",
          flush=True)
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()

"""Does a crossing pedestrian walk with a companion? The rule was fixed before any speed was looked at.

In a frame of crosser c another person o is "near" if the distance between the box centres is at most CD box heights
of c and the heights of the two boxes differ by at most a factor CR. c has a companion if one o is near in at least
FRAC of c's frames and, where the direction counts, o moves sideways in c's direction at half c's speed or faster
during the shared near frames. any_near_loose: in some frame someone is near c under the loose distance and ratio.
"""
import numpy as np
import pandas as pd
import polars as pl

from utils.crossing.track_joining import join_track_pieces

# share of frames, distance (box heights), ratio of box heights, same direction
VARIANTS = {"primary": (0.70, 1.00, 1.25, True), "strict": (0.90, 0.75, 1.15, True),
            "loose": (0.50, 1.50, 1.43, False)}
LOOSE_CD, LOOSE_CR = 1.50, 1.43
ASPECT = (16.0, 9.0)           # width and height of the video frame, so that distances are not distorted


def _slope(f, x):
    f = f - f.mean()
    d = (f ** 2).sum()
    return float((f * (x - x.mean())).sum() / d) if d > 0 else 0.0


def companions(d, crossers, ax=ASPECT[0], ay=ASPECT[1]):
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


def _persons(detections):
    d = detections.filter(pl.col("yolo-id") == 0).to_pandas()
    return pd.DataFrame({"tid": d["unique-id"].astype(str), "f": d["frame-count"].astype(int),
                         "x": d["x-center"].astype(float), "y": d["y-center"].astype(float),
                         "h": d["height"].astype(float)}).drop_duplicates(["tid", "f"])


def segment_companions(detections, path, stem, crossers):
    """Companion flags of the crossers (track ids) of a segment. detections: as read by
    utils.step_frequency.tracks.read_segment(); path: its detection file.

    ids says where the crosser's id was found: among the joined tracks, else among the tracker's own ids, else in the
    unfiltered file."""
    wanted = {str(c) for c in crossers}
    rows = []
    if detections.height:
        joined = join_track_pieces(detections, float(stem.rsplit("_", 1)[1]))
        rows = [dict(r, ids="joined") for r in companions(_persons(joined), sorted(wanted))]
        missing = sorted(wanted - {r["track"] for r in rows})
        if missing:
            rows += [dict(r, ids="raw") for r in companions(_persons(detections), missing)]
        missing = sorted(wanted - {r["track"] for r in rows})
        if missing:
            whole = pl.read_parquet(path) if str(path).endswith(".parquet") else pl.read_csv(path)
            whole = whole.drop_nulls(["unique-id", "frame-count"]).with_columns(
                pl.col("unique-id").cast(pl.Float64).cast(pl.Int64), pl.col("yolo-id").cast(pl.Float64).cast(pl.Int64))
            rows += [dict(r, ids="raw_unfiltered") for r in companions(_persons(whole), missing)]
    rows += [{"track": track, "frames": 0} for track in sorted(wanted - {r["track"] for r in rows})]
    return [dict(r, segment=stem) for r in rows]

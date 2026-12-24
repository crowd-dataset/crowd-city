"""Mapping restricted to a list of segments (stems <video>_<start>_<fps>), for analysis.py in the second stage.

Every locality with at least one listed segment keeps its row; within it only the listed segments (and their videos)
are kept, so analysis.py reads exactly these segments. Writes MAPPING_OUT and a summary line.
Usage: python stage2_mapping.py MAPPING SEGMENTS_CSV MAPPING_OUT   (SEGMENTS_CSV has columns stem, locality_id)"""
import ast
import sys

import pandas as pd


def plist(text):
    return [x.strip() for x in str(text).strip("[]").split(",") if x.strip()]


def restrict(row, wanted):
    videos = plist(row.videos)
    cols = {c: ast.literal_eval(str(row[c])) for c in ("time_of_day", "start_time", "end_time")}
    flat = {c: plist(row[c]) for c in ("vehicle_type", "upload_date", "channel")}
    keep = {c: [] for c in ("videos", "time_of_day", "start_time", "end_time", "vehicle_type", "upload_date",
                            "channel")}
    n = 0
    for i, v in enumerate(videos):
        idx = [j for j, s in enumerate(cols["start_time"][i]) if (v, int(s)) in wanted]
        if not idx:
            continue
        keep["videos"].append(v)
        for c in ("time_of_day", "start_time", "end_time"):
            keep[c].append([cols[c][i][j] for j in idx])
        for c in flat:
            keep[c].append(flat[c][i] if i < len(flat[c]) else "")
        n += len(idx)
    out = row.copy()
    out["videos"] = "[" + ",".join(keep["videos"]) + "]"
    for c in ("time_of_day", "start_time", "end_time"):
        out[c] = str(keep[c]).replace(" ", "")
    for c in flat:
        out[c] = "[" + ",".join(keep[c]) + "]"
    return out, n


def main():
    mapping, segments, out = sys.argv[1:4]
    m = pd.read_csv(mapping, dtype=str, keep_default_na=False)
    s = pd.read_csv(segments, dtype={"stem": str})
    vs = s.stem.str.rsplit("_", n=2)
    wanted = {(a[0], int(a[1])) for a in vs}
    ids = set(s.locality_id.astype(int).astype(str))
    rows, total = [], 0
    for _, r in m[m.id.isin(ids)].iterrows():
        rr, n = restrict(r, wanted)
        if n:
            rows.append(rr)
            total += n
    pd.DataFrame(rows, columns=m.columns).to_csv(out, index=False)
    print(f"localities {len(rows)}, segments {total} of {len(s)} listed")


if __name__ == "__main__":
    main()

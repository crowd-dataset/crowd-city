"""Same detection files (docs/protocol_small_settlements.md, "Checks before any outcome", 4): for 50 segments of the
main sample drawn at random (seed 20261223), the box file now on the file server against the local Parquet copy that
the main analysis read: rows, track ids and boxes. Also lists which of these segments, and which of the new segments,
appear in the file server's records of moved, trimmed or cut box files (data/moves-*.tsv).

    python -m tools.full_run.small_settlements.same_files draw --segments MAIN_SEGMENTS --out LIST
    python -m tools.full_run.small_settlements.same_files compare --list LIST --server DIR --local DIR \
        --moves DIR --new NEW_SEGMENTS --out FILE
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

SEED = 20261223
N = 50
BOX = ["x-center", "y-center", "width", "height"]


def draw(args):
    stems = sorted(pd.read_csv(args.segments, dtype={"stem": str}).stem)
    pick = np.random.default_rng(SEED).choice(len(stems), N, replace=False)
    Path(args.out).write_text("\n".join(stems[i] for i in sorted(pick)) + "\n")
    print(f"drew {N} of {len(stems)} main-sample segments (seed {SEED})")


def read(path):
    d = pl.read_parquet(path) if str(path).endswith(".parquet") else pl.scan_csv(str(path)).collect()
    return d.to_pandas()


def moves_index(folder):
    """basename stem -> list of (file, action) for every record in which the stem is the old or the new file."""
    index = {}
    for path in sorted(Path(folder).glob("moves-*.tsv")):
        for line in path.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            for name in (parts[0], parts[2]):
                if name:
                    stem = Path(name).name.rsplit(".", 1)[0]
                    index.setdefault(stem, []).append((path.name, parts[3][:60]))
    return index


def compare(args):
    stems = Path(args.list).read_text().split()
    moves = moves_index(args.moves)
    rows = []
    for stem in stems:
        server, local = Path(args.server) / f"{stem}.csv", Path(args.local) / f"{stem}.parquet"
        r = {"stem": stem, "on_server": server.exists(),
             "moves": "; ".join(f"{a}: {b}" for a, b in moves.get(stem, []))}
        if server.exists():
            a, b = read(server), read(local)
            r.update(rows_server=len(a), rows_local=len(b))
            key = ["frame-count", "unique-id", "yolo-id"]
            same_cols = list(a.columns) == list(b.columns)
            r["same_columns"] = same_cols
            if same_cols:
                sa = a.sort_values(key + BOX).reset_index(drop=True)
                sb = b.sort_values(key + BOX).reset_index(drop=True)
                r["identical"] = bool(len(sa) == len(sb) and sa.equals(sb))
            else:
                r["identical"] = False
            ta, tb = set(a["unique-id"].astype(str)), set(b["unique-id"].astype(str))
            r.update(tracks_server=len(ta), tracks_local=len(tb), tracks_common=len(ta & tb))
            # every row of the server's file found unchanged (all columns) in the local copy?
            cols = list(a.columns) if same_cols else key + BOX
            inside = a[cols].drop_duplicates().merge(b[cols].drop_duplicates(), on=cols, how="left", indicator=True)
            share = float((inside._merge == "both").mean()) if len(inside) else np.nan
            r["server_rows_unchanged_in_local"] = round(share, 6)
            r["frames_server"] = f"{a['frame-count'].min()}-{a['frame-count'].max()}" if len(a) else ""
            r["frames_local"] = f"{b['frame-count'].min()}-{b['frame-count'].max()}" if len(b) else ""
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(args.out, index=False)
    new = sorted(pd.read_csv(args.new, dtype={"stem": str}).stem)
    touched_new = [s for s in new if s in moves]
    summary = {"segments": len(t), "on_server": int(t.on_server.sum()),
               "identical": int(t.get("identical", pd.Series(dtype=bool)).fillna(False).sum()),
               "in_move_records": int((t.moves != "").sum()),
               "new_segments": len(new), "new_segments_in_move_records": len(touched_new),
               "new_segments_in_move_records_by_file": pd.Series(
                   [m[0] for s in touched_new for m in moves[s][:1]]).value_counts().to_dict()}
    Path(args.out.replace(".csv", ".json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(t.drop(columns=["moves"]).loc[~t.get("identical", False).fillna(False)].to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("draw")
    a.add_argument("--segments", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("compare")
    for k in ("--list", "--server", "--local", "--moves", "--new", "--out"):
        b.add_argument(k, required=True)
    args = ap.parse_args()
    {"draw": draw, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()

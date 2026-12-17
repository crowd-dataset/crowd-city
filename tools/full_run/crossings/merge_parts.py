"""Merge the parts of the run (RUN/parts.json, RUN/parts/<name>/out/) into RUN/merged/:

  crossing_speed/*.csv   the five per-city / per-track / per-source tables, by merge_tables.py
  results.pickle         one 44-item tuple as analysis.py writes it, merged from the pickles of the parts:
      per-city dicts (keys "<locality>_<lat>_<lon>_<0|1>") and per-segment dicts (keys = stems): union, a key in two
        parts is a PROBLEM; ints 1-9: summed; DataFrames 26 and 40 (mapping rows): concatenated;
      country-level items (27 28 31 32 35 38 39 42) and the max/min items 33 34 cannot be merged by union: None;
      item 43 (meta): the first part's config; its "segmentation" dict merged the same way (per-locality keys only).
    python merge_parts.py [--allow-missing]
Exit 1 if a check fails (unless --allow-missing: writes and says PARTIAL)."""
from pathlib import Path
import argparse
import json
import os
import pickle
import subprocess
import sys

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN  # noqa: E402

OUT = RUN / "merged"
COUNTRY_ITEMS = {27, 28, 31, 32, 35, 38, 39, 42, 33, 34}
ap = argparse.ArgumentParser()
ap.add_argument("--allow-missing", action="store_true")
args = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

plan = json.load(open(RUN / "parts.json"))
names = [s["name"] for s in plan["parts"]]
assert len(names) == len(set(names))
cmd = [sys.executable, str(Path(__file__).with_name("merge_tables.py")), "--plan", str(RUN / "parts.json"),
       "--out", f"{OUT}/crossing_speed"]
rc = subprocess.call(cmd + (["--allow-missing"] if args.allow_missing else []))
print("merge_tables exit", rc, flush=True)

problems, missing, merged, origin = [], [], None, {}


def union(dst, src, item, part):
    for k, v in src.items():
        if k in dst:
            problems.append(f"item {item}: key {k} in {origin.get((item, k))} and {part}")
        dst[k] = v
        origin[(item, k)] = part


for name in names:
    path = f"{RUN}/parts/{name}/out/results.pickle"
    if not os.path.isfile(path):
        missing.append(name)
        continue
    r = list(pickle.load(open(path, "rb")))
    if len(r) != 44:
        problems.append(f"{name}: pickle has {len(r)} items, not 44")
        continue
    if merged is None:
        merged = [None] * 44
        for i, x in enumerate(r):
            if i in COUNTRY_ITEMS:
                continue
            merged[i] = {} if isinstance(x, dict) else (0 if isinstance(x, int) else [])
        merged[43] = {k: v for k, v in r[43].items() if k != "segmentation"}
        merged[43]["segmentation"] = {}
    for i, x in enumerate(r):
        if i in COUNTRY_ITEMS:
            continue
        if i == 43:
            for k, v in (x.get("segmentation") or {}).items():
                if "country" in k:
                    continue
                if k == "diagnostics":  # run-level counters, not per locality: kept per part
                    merged[43]["segmentation"].setdefault("diagnostics_by_part", {})[name] = v
                    continue
                if isinstance(v, dict):
                    merged[43]["segmentation"].setdefault(k, {})
                    union(merged[43]["segmentation"][k], v, f"43.segmentation.{k}", name)
        elif isinstance(x, dict):
            union(merged[i], x, i, name)
        elif isinstance(x, int):
            merged[i] += x
        elif isinstance(x, pl.DataFrame):
            merged[i].append(x)
        else:
            problems.append(f"{name}: item {i} has unexpected type {type(x).__name__}")
if merged is not None:
    for i in (26, 40):
        merged[i] = pl.concat(merged[i], how="diagonal_relaxed") if merged[i] else None
        if merged[i] is not None and merged[i]["id"].n_unique() != merged[i].height:
            problems.append(f"item {i}: a locality id appears in more than one part's mapping rows")
    merged[43]["merge"] = {"parts": len(names) - len(missing), "missing_parts": missing,
                           "not_merged": sorted(COUNTRY_ITEMS), "problems": problems}
    with open(f"{OUT}/results.pickle.tmp", "wb") as h:
        pickle.dump(tuple(merged), h, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(f"{OUT}/results.pickle.tmp", f"{OUT}/results.pickle")
print(f"pickles merged: {len(names) - len(missing)} of {len(names)}; missing {missing}")
print(f"cities in item 22: {len({k.rsplit('_', 1)[0] for k in (merged or [{}] * 44)[22]})}" if merged else "no pickle")
for p in problems[:50]:
    print("  PROBLEM:", p)
ok = rc == 0 and not missing and not problems
print("MERGE-OK" if ok else "MERGE-PARTIAL" if args.allow_missing else "MERGE-FAILED")
sys.exit(0 if ok or args.allow_missing else 1)

"""Merge the crossing-speed tables of the parts of the run.

    python merge_tables.py --plan PLAN --out DIR [--allow-missing]

The pipeline (analysis.py) ran in parts, each on its own localities. PLAN lists them ("parts": name, entry_ids;
"places": locality id -> name). For every part, RUN/parts/<name>/out/_output/crossing_speed/<file>.csv holds the five
per-city / per-track files analysis.py writes; they are concatenated into DIR.
Checks on crowd_crossing_speed_by_city.csv: one row per (locality, state, country); no city in two parts; every listed
entry present. Exits 1 if a check fails (unless --allow-missing, which still writes what there is)."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN  # noqa: E402

FILES = ("crowd_crossing_speed_by_city.csv", "crowd_crossing_speed_tracks.csv",
         "crowd_crossing_relative_motion_by_city.csv", "crowd_crossing_relative_motion_sources.csv",
         "crowd_crossing_relative_motion_tracks.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=RUN / "merged/crossing_speed")
ap.add_argument("--allow-missing", action="store_true")
ap.add_argument("--plan", default=RUN / "parts.json")
args = ap.parse_args()
plan = json.load(open(args.plan))
places = {int(k): tuple(v) for k, v in plan["places"].items()}  # locality id -> (locality, state, iso3)

problems, merged, no_table = [], {f: [] for f in FILES}, []
fields = {}
seen = {}
for part in plan["parts"]:
    folder = f"{RUN}/parts/{part['name']}/out/_output/crossing_speed"
    if not os.path.isfile(f"{folder}/{FILES[0]}"):
        no_table.append(part["name"])
        continue
    for name in FILES:
        path = f"{folder}/{name}"
        if not os.path.isfile(path):
            continue
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for col in reader.fieldnames or []:
                fields.setdefault(name, [])
                if col not in fields[name]:
                    fields[name].append(col)
            rows = list(reader)
        if name == FILES[0]:
            for row in rows:
                key = (row["locality"], row["state"], row["country"])
                if key in seen:
                    problems.append(f"duplicate city {key} in {seen[key]} and {part['name']}")
                seen[key] = part["name"]
        merged[name] += rows

# which entries have a row: rows carry (locality, state, country); match on locality + state
have = {(k[0].strip().lower(), (k[1] or "").strip().lower()) for k in seen}
missing = []
for part in plan["parts"]:
    for entry, ids in part["entry_ids"].items():
        found = any((places[i][0].strip().lower(), (places[i][1] or "").strip().lower()) in have for i in ids)
        if not found:
            missing.append(f"{entry} ({part['name']})")
cities = len(seen)
print(f"parts with a table: {len(plan['parts']) - len(no_table)} of {len(plan['parts'])}; without: {no_table}")
print(f"distinct cities in the merged table: {cities}; entries without a row: {len(missing)}")
for m in missing:
    print("  missing:", m)
for p in problems:
    print("  PROBLEM:", p)
ok = not problems and not missing and not no_table
if not ok and not args.allow_missing:
    print("MERGE-CHECK-FAILED (nothing written; rerun with --allow-missing to write a partial table)")
    sys.exit(1)
os.makedirs(args.out, exist_ok=True)
for name, rows in merged.items():
    if not rows:
        continue
    if name == FILES[0]:
        rows.sort(key=lambda r: (r["country"], r["locality"], r["state"]))
    with open(f"{args.out}/{name}", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields[name], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
print(("MERGE-OK" if ok else "MERGE-PARTIAL"), f"-> {args.out}/{FILES[0]} ({cities} cities)")

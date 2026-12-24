"""Segments of the small-settlement extension (docs/protocol_small_settlements.md): car footage of the localities that
the main analysis did not analyse and that lie outside any urban centre (set "outside") or in an urban centre of fewer
than 200,000 inhabitants (set "small_centre"), with a CROWD box file.

    python -m tools.full_run.small_settlements.selection --mapping MAPPING --listing LISTING --out FOLDER

MAPPING: the CROWD mapping of 28 October 2026 (commit b599b967) with its vehicle_type column (the stored
results/full_run/localities/mapping.csv.gz has every other column and is checked against it). LISTING: names (and
sizes) of the box files, one "name<TAB>bytes" per line (gzip allowed). Writes FOLDER/segments.csv.gz (one row per
segment), FOLDER/localities.csv.gz and FOLDER/selection_summary.json.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
STORED = REPO / "results" / "full_run"
CAR = 0
SMALL_CENTRE = 200_000


def flat(text):
    text = str(text).strip()
    if text in ("", "nan", "[]"):
        return []
    return [x.strip() for x in text.strip("[]").split(",")]


def nested(text):
    inners = re.findall(r"\[([^\[\]]*)\]", str(text)[1:-1])
    return [[x.strip() for x in inner.split(",") if x.strip()] for inner in inners]


def segments_of(mapping):
    rows = []
    for r in mapping.itertuples(index=False):
        videos, starts, ends = flat(r.videos), nested(r.start_time), nested(r.end_time)
        tod, vtype, upload, channel = nested(r.time_of_day), flat(r.vehicle_type), flat(r.upload_date), flat(r.channel)
        for i, video in enumerate(videos):
            for j, (a, b) in enumerate(zip(starts[i], ends[i])):
                rows.append({"locality_id": int(r.id), "video": video, "start": int(float(a)),
                             "duration_s": float(b) - float(a),
                             "vehicle_type": (int(float(vtype[i])) if i < len(vtype) and vtype[i] not in ("", "nan")
                                              else -1),
                             "time_of_day": int(float(tod[i][j])) if i < len(tod) and j < len(tod[i]) else -1,
                             "upload_year": int(upload[i][-4:]) if i < len(upload) and len(upload[i]) >= 4 else -1,
                             "channel": channel[i] if i < len(channel) else ""})
    return pd.DataFrame(rows)


def check_against_stored(mapping):
    """The mapping must be the one of the main analysis: same ids, places, videos and segment times."""
    stored = pd.read_csv(STORED / "localities" / "mapping.csv.gz")
    cols = ["id", "locality", "iso3", "population_locality", "videos", "start_time", "end_time", "time_of_day"]
    a = mapping[cols].sort_values("id").reset_index(drop=True).astype(str)
    b = stored[cols].sort_values("id").reset_index(drop=True).astype(str)
    if a.shape != b.shape or not (a == b).all().all():
        raise SystemExit("The mapping differs from results/full_run/localities/mapping.csv.gz: "
                         "not the 28 October one.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--listing", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mapping = pd.read_csv(args.mapping)
    check_against_stored(mapping)
    ghsl = pd.read_csv(STORED / "localities" / "ghsl_match.csv.gz")
    analysed = {int(k) for k in json.loads((STORED / "footage" / "analysed_localities.json").read_text())["places"]}

    places = mapping[["id", "locality", "state", "country", "iso3", "continent", "population_locality"]].merge(
        ghsl[["id", "match", "ucdb_name", "ucdb_pop"]], on="id", how="left")
    places["analysed"] = places.id.isin(analysed)
    outside = (places.match == "unmatched") & ~places.analysed
    matched = places.match.isin(["contains", "nearest_within_10km"])
    small = matched & (places.ucdb_pop < SMALL_CENTRE) & ~places.analysed
    places["set"] = None
    places.loc[outside, "set"] = "outside"
    places.loc[small, "set"] = "small_centre"
    places["size_S"] = places.ucdb_pop.where(places.match.isin(["contains", "nearest_within_10km"]),
                                             places.population_locality)

    seg = segments_of(mapping).merge(places[["id", "set", "iso3"]].rename(columns={"id": "locality_id"}),
                                     on="locality_id")
    seg = seg[seg.set.notna() & (seg.vehicle_type == CAR)].copy()

    listing = pd.read_csv(args.listing, sep="\t", header=None, names=["name", "bytes"])
    listing = listing[listing.name.str.endswith(".csv")]
    listing["stem"] = listing.name.str[:-4]
    listing["key"] = listing.stem.str.rsplit("_", n=1).str[0]
    doubles = listing[listing.key.duplicated(keep=False)]
    files = listing.sort_values("name").drop_duplicates("key").set_index("key")
    seg["key"] = seg.video + "_" + seg.start.astype(str)
    seg["stem"] = seg.key.map(files.stem)
    seg["bbox_bytes"] = seg.key.map(files.bytes)
    seg["has_box_file"] = seg.stem.notna()
    seg["key_has_several_files"] = seg.key.isin(set(doubles.key))

    seg = seg.drop(columns=["key"]).sort_values(["set", "locality_id", "video", "start"])
    seg.to_csv(out / "segments.csv.gz", index=False)
    places[places.set.notna()].to_csv(out / "localities.csv.gz", index=False)

    summary = {}
    for name, g in [("outside", seg[seg.set == "outside"]), ("small_centre", seg[seg.set == "small_centre"]),
                    ("both", seg)]:
        b = g[g.has_box_file]
        summary[name] = {"localities_with_car_footage": int(g.locality_id.nunique()), "segments": len(g),
                         "videos": int(g.video.nunique()), "hours": round(g.duration_s.sum() / 3600, 1),
                         "countries": int(g.iso3.nunique()), "segments_with_box_file": len(b),
                         "localities_with_box_file": int(b.locality_id.nunique()),
                         "hours_with_box_file": round(b.duration_s.sum() / 3600, 1),
                         "box_file_gb": round(b.bbox_bytes.sum() / 1e9, 2),
                         "segments_with_several_box_files": int(g.key_has_several_files.sum())}
    summary["localities_in_set"] = {k: int(v) for k, v in places.set.value_counts().items()}
    (out / "selection_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

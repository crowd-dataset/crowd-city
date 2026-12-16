"""Every frame-rate field of the surface-label manifests (RUN/surface_labels/manifest/<stem>.json), one row per stem.
Where a segment had been labelled in more than one copy of the store, store and copies record it (RUN/surface_labels_*/
are read after the main store); video_fps_values lists the rates of all copies."""
import sys
from pathlib import Path
import csv
import glob
import gzip
import json
import os

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import RUN, remade  # noqa: E402

stores = [RUN / "surface_labels"] + sorted(RUN.glob("surface_labels_*"))
F = ["store", "stem", "stem_rate", "detection_fps", "source_fps", "video_fps", "first_source_frame",
     "first_frame_number", "start_seconds", "video_id", "schema", "producer", "n_tracks", "other_fps_keys"]
best, ncopy, vals = {}, {}, {}
with gzip.open(remade("footage/frame_rates_all_copies.csv.gz"), "wt", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(F)
    for s in stores:
        tag = "main" if s.name == "surface_labels" else s.name.split("_", 2)[2]
        for p in glob.glob(f"{s}/manifest/*.json"):
            stem = os.path.basename(p)[:-5]
            try:
                d = json.load(open(p))
            except Exception:  # noqa: BLE001
                d = {"schema": "UNREADABLE"}
            other = ";".join(sorted(k for k in d if "fps" in k.lower() or "rate" in k.lower()
                                    if k not in ("detection_fps", "source_fps", "video_fps")))
            row = [tag, stem, stem.rsplit("_", 1)[1], d.get("detection_fps"), d.get("source_fps"), d.get("video_fps"),
                   d.get("first_source_frame"), d.get("first_frame_number"), d.get("start_seconds"), d.get("video_id"),
                   d.get("schema"), d.get("producer"), len(d.get("track_ids") or []), other]
            w.writerow(row)
            ncopy[stem] = ncopy.get(stem, 0) + 1
            vals.setdefault(stem, set()).add(d.get("video_fps"))
            if stem not in best:
                best[stem] = row
with gzip.open(remade("footage/frame_rates.csv.gz"), "wt", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(F + ["copies", "video_fps_values"])
    for stem, row in sorted(best.items()):
        v = sorted(str(x) for x in vals[stem])
        w.writerow(row + [ncopy[stem], "|".join(v)])
print("stems", len(best), "copies", sum(ncopy.values()), "stores", len(stores))

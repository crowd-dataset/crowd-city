"""Reproduce the draw of footage (at most 200 hours per locality) with the run's settings: n_cities 1000,
max_footage_hours_per_city 200.0, footage_sampling_seed 42, target_crossings_per_city null, vehicles_analyse [0].
The draw is the repository's own code (analysis._select_cities_by_footage, MetaData._build_indexes), run with the
available detection files = the files of inputs/footage/segment_frames.csv.gz.
Writes selection_draw.csv.gz (every drawn segment: key, id, effective duration, full mapping duration) and .json."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, REPO, remade  # noqa: E402
os.chdir(REPO)
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

from utils.core import common  # noqa: E402

CFG = {"max_footage_hours_per_city": 200.0, "footage_sampling_seed": 42, "target_crossings_per_city": None,
       "vehicles_analyse": [0], "n_cities": 1000}
_d = json.load(open("default.config"))
_d.update(CFG)
common._CONFIG_CACHE[("config", "default.config")] = _d      # the run's settings; no config file is read or written
import analysis  # noqa: E402
from utils.core.metadata import MetaData  # noqa: E402

SF = pd.read_csv(INPUTS / "footage/segment_frames.csv.gz")
k = SF.stem.str.rsplit("_", n=2)
MetaData._available_segments_cache = {(v, int(s)) for v, s in zip(k.str[0], k.str[1])}
mp = pl.read_csv(INPUTS / "localities/mapping.csv")
df = analysis._select_cities_by_footage(mp, analysis._normalise_city_limit(CFG["n_cities"]))
_, seg = MetaData._build_indexes(df)
full = {}
for r in df.iter_rows(named=True):
    vids = MetaData._parse_videos_cell(r["videos"])
    for v, sl, el in zip(vids, MetaData._safe_literal_eval(r["start_time"]),
                         MetaData._safe_literal_eval(r["end_time"])):
        for a, b in zip(sl, el):
            full.setdefault(f"{v}_{int(a)}", float(b) - float(a))
S = pd.DataFrame([(f"{v}_{s}", int(rid), float(d)) for (v, s), (rid, d) in seg.items()],
                 columns=["key", "id", "dur_drawn_s"])
S["dur_full_s"] = S.key.map(full)
S.to_csv(remade("footage/selection_draw.csv.gz"), index=False)
json.dump({"config": CFG, "localities_indexed": df.height, "segments_drawn": len(S), "available_files": len(SF),
           "hours_drawn": S.dur_drawn_s.sum() / 3600}, open(remade("footage/selection_draw.json"), "w"), indent=1)
print(len(S), S.dur_drawn_s.sum() / 3600)

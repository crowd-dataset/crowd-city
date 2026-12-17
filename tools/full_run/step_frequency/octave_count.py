"""Among the valid readings of the chosen definition (rule in utils/step_frequency/definitions.py): the
number with octave == 1
(halved), and the number whose rate equals the stem's integer."""
import sys
from pathlib import Path
import json
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN, remade  # noqa: E402
SRC = RUN / "step_frequency/track_features/all_tracks_v2features.parquet"
d = pl.read_parquet(SRC, columns=["stem", "cls", "rule_d", "selected", "dur_s", "med_h", "rider_share", "cad_v1",
                                  "q_v1", "octave", "p1", "p2", "peak_raw", "rate"]).filter(pl.col("cls") ==
                                                                                            "person").to_pandas()
raw = np.round(d.peak_raw.fillna(-9) * 100)
dom = np.where(d.p2.notna() & (d.p2 > 0), d.p1 / d.p2.where(d.p2 > 0, 1), np.inf)
v = (d.cad_v1.notna() & (d.q_v1 >= 20.58) & (raw >= 140) & (raw <= 260) & (dom >= 1.0) & (d.dur_s >= 3) &
     (d.med_h >= 0.08) & ~(d.rider_share.fillna(0) >= 0.2))
e = d[v]
cr = (e.rule_d == 1) | (e.selected == 1)
srate = e.stem.str.rsplit("_", n=1).str[1].astype(float)
out = {"valid": int(len(e)), "octave_values": {str(k): int(n) for k, n in e.octave.value_counts(dropna=False).items()},
       "halved_valid": int((e.octave == 1).sum()), "halved_valid_crossers": int(((e.octave == 1) & cr).sum()),
       "halved_valid_selected": int(((e.octave == 1) & (e.selected == 1)).sum()),
       "cad_130_valid": int((e.cad_v1.round(2) == 1.30).sum()),
       "halved_and_130": int(((e.octave == 1) & (e.cad_v1.round(2) == 1.30)).sum()),
       "rate_eq_stem_valid": int((e.rate == srate).sum()),
       "rate_eq_stem_stems": int(e[e.rate == srate].stem.nunique()),
       "rate_ne_stem_valid": int((e.rate != srate).sum())}
json.dump(out, open(remade("step_frequency/octave_count.json"), "w"))
print(json.dumps(out))

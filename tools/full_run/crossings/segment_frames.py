"""Rows and first/last frame-count of every detection file (RUN/detections/<video>_<start>_<fps>.parquet), from the
parquet row-group statistics (no data read). Output: stem, rows, f_min, f_max, fps."""
from pathlib import Path
import glob
import gzip
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN, remade  # noqa: E402

dst = remade("footage/segment_frames.csv.gz")
files = sorted(glob.glob(f"{RUN}/detections/*.parquet"))
with gzip.open(f"{dst}.part", "wt") as f:
    f.write("stem,rows,f_min,f_max,fps,error\n")
    for i, p in enumerate(files):
        stem = os.path.basename(p)[:-8]
        try:
            m = pq.ParquetFile(p).metadata
            j = [m.schema.column(k).name for k in range(m.num_columns)].index("frame-count")
            lo, hi = [], []
            for g in range(m.num_row_groups):
                st = m.row_group(g).column(j).statistics
                if st is not None and st.has_min_max:
                    lo.append(st.min)
                    hi.append(st.max)
            f.write(f"{stem},{m.num_rows},{min(lo) if lo else ''},{max(hi) if hi else ''},{stem.rsplit('_', 1)[1]},\n")
        except Exception as e:  # noqa: BLE001
            f.write(f"{stem},,,,,{type(e).__name__}\n")
        if i % 5000 == 0:
            print(i, len(files), flush=True)
os.replace(f"{dst}.part", dst)
print("done", len(files), flush=True)

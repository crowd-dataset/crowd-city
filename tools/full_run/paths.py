"""Where these scripts read and write.

INPUTS: the folder with the input tables (README.md lists them); environment variable CROWD_FULL_RUN_INPUTS, default
_output/full_run/inputs/. OUTPUT: the folder of everything the scripts write; CROWD_FULL_RUN_OUTPUT, default
_output/full_run/output/. Neither folder is part of the repository.

RUN: the folder of the run of analysis.py over all footage, only for the scripts that need the detection files;
CROWD_FULL_RUN, default _output/full_run/run/. It holds detections/<stem>.parquet (one file per segment, stem =
<video>_<start>_<fps>), checkpoints/batch_*.pickle and surface_labels/ (written by analysis.py), parts.json and parts/
(the output of each part of the run), left_out_stems.json, waymo_processed/, and what these scripts add.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO / "_output" / "full_run"
INPUTS = Path(os.environ.get("CROWD_FULL_RUN_INPUTS") or WORK / "inputs").expanduser().resolve()
OUTPUT = Path(os.environ.get("CROWD_FULL_RUN_OUTPUT") or WORK / "output").expanduser().resolve()
RUN = Path(os.environ.get("CROWD_FULL_RUN") or WORK / "run").expanduser().resolve()
# modules of the repository and of these folders
for _p in (REPO, *sorted(p for p in HERE.glob("*") if p.is_dir())):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))


def remade(name):
    """Path for an input table written again by a script: OUTPUT/remade/<name>, never the input itself."""
    p = OUTPUT / "remade" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

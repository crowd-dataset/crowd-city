"""Where the scripts read and write.

INPUTS: the folder with the input files (README.md lists them); environment variable CROWD_PAPER_INPUTS, default
paper_analysis/inputs/. OUTPUT: the folder of everything the scripts write; CROWD_PAPER_OUTPUT, default
paper_analysis/output/. Neither folder is part of the repository.

RUN: the folder of the pipeline's own run, only for the scripts of upstream/ that need the detection files;
CROWD_PAPER_RUN, default paper_analysis/run/. It holds detections/<stem>.parquet (one file per segment, stem =
<video>_<start>_<fps>), checkpoints/batch_*.pickle and surface_labels/ (written by analysis.py), parts.json and parts/
(the output of each part of the run), left_out_stems.json, waymo_processed/, and what these scripts add.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
INPUTS = Path(os.environ.get("CROWD_PAPER_INPUTS") or HERE / "inputs").expanduser().resolve()
OUTPUT = Path(os.environ.get("CROWD_PAPER_OUTPUT") or HERE / "output").expanduser().resolve()
RUN = Path(os.environ.get("CROWD_PAPER_RUN") or HERE / "run").expanduser().resolve()
# modules of the repo and of upstream/
for _p in (REPO, *sorted(p for p in (HERE / "upstream").glob("*") if p.is_dir())):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))


def remade(name):
    """Path for an input table written again by an upstream script: OUTPUT/remade/<name>, never the input itself."""
    p = OUTPUT / "remade" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def label(path):
    """Path as text for the source columns: inputs/..., output/... or relative to the repository."""
    path = Path(os.path.abspath(path))          # links are not followed: an input keeps its name here
    for root, name in ((INPUTS, "inputs"), (OUTPUT, "output"), (HERE, "")):
        if path.is_relative_to(root):
            return str(Path(name) / path.relative_to(root))
    return str(path.relative_to(REPO))


def find(name):
    """The file a source text names (the reverse of label)."""
    top, _, rest = str(name).partition("/")
    return {"inputs": INPUTS, "output": OUTPUT, "build": HERE / "build", "upstream": HERE / "upstream"}.get(top,
                                                                                                            REPO /
                                                                                                            top) / rest

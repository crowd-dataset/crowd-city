"""companions.csv.gz: the companions of all crossings with a reliable speed at the exact frame rate = the first run of
companion.py, followed by the crossings that gained a reliable speed (companion.py --added). The added run also holds a
few crossings of the first run as a control; these must be equal and are not added twice."""
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402

first = gzip.open(INPUTS / "crossings/companions_name_rate.csv.gz", "rt").read().splitlines()
added = gzip.open(INPUTS / "crossings/companions_added.csv.gz", "rt").read().splitlines()
col = first[0].split(",")
assert added[0] == first[0]


def key(line):
    cells = line.split(",")
    return cells[col.index("segment")], cells[col.index("track")]


known = {key(x): x for x in first[1:]}
assert all(known[key(x)] == x for x in added[1:] if key(x) in known)
new = [x for x in added[1:] if key(x) not in known]
with gzip.open(remade("crossings/companions.csv.gz"), "wt") as h:
    h.write("\n".join(first + new) + "\n")
print(len(first) - 1, "crossings +", len(new))

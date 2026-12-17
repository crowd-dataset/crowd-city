"""The lidar results that the repository stores (results/full_run/lidar/): summary.json, the draws of the elasticity of
step frequency, and two numbers per pedestrian without any identifier of the recording (speed or step frequency beside
lidar speed). Reads the detailed tables of Waymo and Argoverse 2 in INPUTS and av2_tests.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
from utils.city_size.sources import STORED, Tables  # noqa: E402
from utils.lidar.conversion import conversion_constants  # noqa: E402
from utils.lidar.pedestrians import summarise  # noqa: E402

out = remade("lidar/summary.json").parent
summary = summarise(lambda name: INPUTS / name, conversion_constants(Tables(STORED)), out)
print(json.dumps(summary, indent=1, default=str)[:1500])

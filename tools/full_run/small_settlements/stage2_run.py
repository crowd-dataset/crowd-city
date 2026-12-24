"""Second stage of the small-settlement extension: analysis.py with the configuration of the main analysis's final pass
on a list of segments, reading the video windows over SFTP from the video host instead of over HTTP from the file
server (same files, same ffmpeg input seeking; only the bytes of the windows are read).

Usage (from a copy of the repository, with CROWD_BATCH_CHECKPOINTS set by the caller):
    python stage2_run.py CONFIG_BASE MAPPING CITIES_JSON VIDEO_LISTING WORKDIR

CONFIG_BASE: the final pass's config (config.lin5080); MAPPING: the mapping restricted to the segments to run;
CITIES_JSON: the locality keys to analyse; VIDEO_LISTING: tsv of <path on the video host> <size>; WORKDIR: gets config,
seg/ (a new road-label store) and the output. The host and user come from the environment (VIDEO_HOST, VIDEO_USER);
authentication is by ssh key, no password is used or stored."""
import gzip
import json
import os
import runpy
import sys
from pathlib import Path

base, mapping, cities, listing, work = sys.argv[1:6]
work = Path(work)
(work / "seg").mkdir(parents=True, exist_ok=True)
config = json.load(open(base))
config.update({
    "mapping": mapping,
    "seg_data": [str(work / "seg")],
    "segmentation_parallel_videos": int(os.environ.get("STAGE2_PARALLEL", "2")),  # segments in flight: readers
    "n_cities": 0,                          # every locality of the restricted mapping
    "fetch_detections_on_demand": False,    # only the local detection files
    "sync_parquet_on_start": False,
    "cities_analyse": json.load(open(cities)),
})
for key in ("data", "parquet_data", "waymo_dataset_path"):
    if os.environ.get(f"STAGE2_{key.upper()}"):
        value = os.environ[f"STAGE2_{key.upper()}"]
        config[key] = value.split(":") if key != "waymo_dataset_path" else value
json.dump(config, open("config", "w"), indent=2)

opener = gzip.open if listing.endswith(".gz") else open
paths = {}
with opener(listing, "rt") as handle:
    for line in handle:
        path = line.split("\t")[0]
        paths.setdefault(Path(path).stem, path)
host, user = os.environ["VIDEO_HOST"], os.environ["VIDEO_USER"]

sys.path.insert(0, os.getcwd())
import utils.segmentation.crossing_pass as crossing_pass  # noqa: E402
from utils.segmentation.pipeline import SegmentationPipeline  # noqa: E402

# one reader per segment in flight: at most two readers on the video host
crossing_pass.CAMERA_SHIFT_READS_PER_SEGMENT = 1


def _video_source(self, video_id):
    path = paths.get(str(video_id))
    if path is None:
        self._count("videos_unresolved", 1)
        return None
    return f"sftp://{user}@{host}{path}"


SegmentationPipeline._video_source = _video_source

gate = os.environ.get("STAGE2_WAIT_FOR")
if gate:                                           # no video is read before this file exists (check 1 passed)
    import time
    _select = crossing_pass.select_road_crossings

    def _gated(*args, **kwargs):
        while not os.path.exists(gate):
            time.sleep(60)
        print(f"{time.strftime('%F %T')} gate {gate} found: road-crossing selection starts", flush=True)
        return _select(*args, **kwargs)

    crossing_pass.select_road_crossings = _gated
sys.argv = ["analysis.py"]
runpy.run_path("analysis.py", run_name="__main__")

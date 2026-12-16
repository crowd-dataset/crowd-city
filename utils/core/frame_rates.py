"""The exact frame rate of a detection segment.

Detection files are named ``{video}_{start}_{fps}`` with the frame rate rounded
to an integer, so a 29.97 fps video is labelled 30, and a few names are further
off. Durations and speeds need the video's own rate. It is looked up, in order:

1. in the segment's manifest of the road-surface label store (``seg_data``),
   where the segmentation pass records the rate ffprobe read from the video;
2. in the optional CSV named by ``CROWD_FRAME_RATES`` (columns ``stem`` or
   ``video_id``, and ``video_fps``), for segments without stored labels.

Only when neither has the segment is the rounded rate of the file name used.
A lookup is all this module does; which frame a row shows is decided elsewhere.
"""

import csv
import math
import os
from functools import lru_cache
from typing import Dict, Optional, Tuple

from utils.core.custom_logger import CustomLogger

logger = CustomLogger(__name__)


def name_fps(stem: str) -> Optional[float]:
    """The rounded rate in a detection file's name, or None."""
    try:
        return _valid(str(stem).rsplit("_", 2)[2])
    except IndexError:
        return None


def _valid(value: object) -> Optional[float]:
    try:
        rate = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return rate if math.isfinite(rate) and rate > 0 else None


@lru_cache(maxsize=1)
def _store():
    from utils.segmentation.store import SurfaceStore, configured_segmentation_root

    root = configured_segmentation_root()
    return SurfaceStore(root) if root else None


@lru_cache(maxsize=1)
def _table() -> Tuple[Dict[str, float], Dict[str, float]]:
    stems: Dict[str, float] = {}
    videos: Dict[str, float] = {}
    path = os.environ.get("CROWD_FRAME_RATES", "").strip()
    if path:
        with open(os.path.expanduser(path), newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                rate = _valid(row.get("video_fps"))
                if rate is None:
                    continue
                if row.get("stem"):
                    stems[str(row["stem"])] = rate
                elif row.get("video_id"):
                    videos[str(row["video_id"])] = rate
    return stems, videos


def recorded_fps(stem: str) -> Optional[float]:
    """The exact rate on record for ``stem``, or None."""
    store = _store()
    manifest = store.read_manifest(str(stem)) if store is not None else None
    rate = _valid((manifest or {}).get("video_fps"))
    if rate is not None:
        return rate
    stems, videos = _table()
    return stems.get(str(stem)) or videos.get(str(stem).rsplit("_", 2)[0])


def segment_fps(stem: str) -> Optional[float]:
    """The exact rate of ``stem``; the rate in its name when none is on record."""
    return recorded_fps(stem) or name_fps(stem)


def clear_cache() -> None:
    _store.cache_clear()
    _table.cache_clear()

"""Video frames for rows of CROWD box files (data/bbox, ``{video}_{start}_{fps}.csv``), for clips, stills and overlays.

Every frame that shows a CROWD box goes through the timing helper of the CROWD repo, ``utils/core/video_timing.py`` of
crowd-dataset/crowd, pinned at commit 696d5487 (2026-12-09) or later, imported from a checkout of that repo: crowd-city keeps no copy of it
and no timing formula of its own (Shadab, 2026-12-09). The checkout is ``$CROWD_REPO``, else
``~/Repos/pedestrians-in-youtube``.

Row k of a box file is the upload's frame ``video_timing.detection_time(segment_start, k, r)`` with r the exact rate
of the video stream (``r_frame_rate``), read with ``FrameReader.frame_at(t, segment_start=segment_start)``. Not
OpenCV's average rate, not a seek by frame number, not the integer in the file name.

A video that is not on this machine is opened by URL; FrameReader cannot read r from such a URL and would fall back to
OpenCV's average without a word, so the caller passes r (from the video's header, e.g. the CROWD repo's
``tools/fetch_rates.py``), and this module stops with an error when it has none.

Records made before a box file was split hold frame-counts of the unsplit file; ``frame_count_in_part`` gives the
count in the part that starts at ``part_start`` (CROWD notes, "Cut splits, frame rate").
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple

_HELPER = None
# The CROWD commit whose helper this module needs: first_frame_at as MoviePy cuts early starts, ffmpeg 7.0/7.1 gap
# filling, FrameReader(path, rate=, offset=) and one start measurement per segment start (pinned 2026-12-09 at the CROWD session's request). Within one frame is
# good enough for the analyses (Shadab's decision); the last slot of a long gap can be one frame off (known limit).
PINNED_COMMIT = "696d5487"


def crowd_repo() -> Path:
    return Path(os.environ.get("CROWD_REPO") or Path.home() / "Repos" / "pedestrians-in-youtube")


def timing():
    """The CROWD repo's ``utils/core/video_timing.py`` module (loaded once from the checkout)."""
    global _HELPER
    if _HELPER is None:
        path = crowd_repo() / "utils" / "core" / "video_timing.py"
        _check_pin(crowd_repo())
        if not path.is_file():
            raise FileNotFoundError(
                f"CROWD timing helper not found at {path}: set CROWD_REPO to a checkout of crowd-dataset/crowd "
                f"(commit {PINNED_COMMIT} or later)."
            )
        spec = importlib.util.spec_from_file_location("crowd_video_timing", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in ("clip_fps", "detection_time", "first_frame_at", "moviepy_seeks", "FrameReader"):
            if not hasattr(module, name):
                raise ImportError(f"{path} has no {name}: it is older than commit {PINNED_COMMIT}.")
        _HELPER = module
    return _HELPER


def _check_pin(repo: Path) -> None:
    """Stop unless the CROWD checkout contains the pinned commit (skipped for a checkout that is not a git repo)."""
    if not (repo / ".git").exists():
        return
    done = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", PINNED_COMMIT, "HEAD"],
                          capture_output=True)
    if done.returncode != 0:
        raise ImportError(f"The CROWD checkout {repo} does not contain commit {PINNED_COMMIT}: pull it first.")


def is_remote(source: str) -> bool:
    return str(source).startswith(("http://", "https://"))


def exact_rate(source: str, rate: Optional[float] = None) -> float:
    """r of ``source``: the given one, else read from a local file with the helper. A URL needs ``rate``."""
    if rate:
        return float(rate)
    if is_remote(source):
        raise ValueError(
            f"No exact frame rate given for {source}: read it from the video's header (CROWD tools/fetch_rates.py) "
            "and pass it; the average rate would put boxes on the wrong frames."
        )
    return float(timing().clip_fps(source))


def frame_count_in_part(frame_count_old: int, old_start: float, part_start: float, rate: float) -> int:
    """Frame-count in the box file of the part starting at ``part_start`` of a row counted in the unsplit file that
    started at ``old_start`` (a part that starts where the old file started keeps its counts)."""
    vt = timing()
    return int(frame_count_old) - (vt.first_frame_at(part_start, rate) - vt.first_frame_at(old_start, rate))


class BoxFrames:
    """Reads the frames of box-file rows of one video, in increasing time.

        with BoxFrames(path_or_url, rate=r) as frames:
            for k, frame in frames.rows(segment_start, [1, 2, 3]):
                ...
    """

    def __init__(self, source: str, rate: Optional[float] = None):
        vt = timing()
        self.source = str(source)
        self.rate = exact_rate(self.source, rate)
        self.reader = vt.FrameReader(self.source, rate=self.rate)
        self._vt = vt

    def time_of(self, segment_start: float, frame_count: float) -> float:
        return self._vt.detection_time(segment_start, frame_count, self.rate)

    def frame(self, segment_start: float, frame_count: float):
        """The frame (BGR) of row ``frame_count`` of the box file of the segment starting at ``segment_start``."""
        return self.reader.frame_at(self.time_of(segment_start, frame_count), segment_start=segment_start)

    def rows(self, segment_start: float, frame_counts: Iterable[float]) -> Iterator[Tuple[float, object]]:
        """``(frame_count, frame)`` for each row, asked for in increasing order; frame is None past the video's end."""
        for k in sorted(frame_counts):
            yield k, self.frame(segment_start, k)

    def close(self) -> None:
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

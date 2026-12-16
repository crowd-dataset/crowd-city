"""Frames for box-file rows (utils/core/box_frames.py) on synthetic videos, no CROWD data (Shadab, 2026-12-09).

Each frame shows its own number as 16 black/white blocks. The truth for row k of a box file of the segment (start, end)
is frame k of the clip MoviePy 1.0.3 makes for (start, end), as the CROWD pipeline made the clips YOLO read. Every row
must give that frame, on a constant-rate video and on a variable-rate one (a gap of dropped frames, as in a
variable-rate upload); the old way of cutting (OpenCV's average rate and a seek by frame number) must fail on the
variable-rate one.

    uv run pytest tests/test_box_frames.py
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("moviepy")

from utils.core import box_frames  # noqa: E402

BITS = 16
CELL = 32
W, H = 4 * CELL, 4 * CELL
RATE = 30
FRAMES = 1800  # 60 s
GAP = range(1000, 1012)  # frames dropped in the variable-rate video (33.33-33.73 s)
# Segments on and off a frame boundary, in the first ~3 s (where MoviePy 1.0.3 decodes forward instead of seeking),
# later, and starting inside the gap of the variable-rate video.
SEGMENTS = [(2.01, 4.0), (20.01, 26.0), (33.5, 34.5), (40.0, 41.5)]
# Segments with the gap inside them. MoviePy 1.0.3 (imageio-ffmpeg 0.6.0, ffmpeg 7.1) shows the frame before the
# 12-frame gap in all 12 slots; the CROWD helper of 2026-12-09 (uncommitted) shows the frame after it in the last slot.
# Reported to the CROWD session 2026-12-09 and accepted there as a known limit (Shadab's decision: one frame at the
# edge of a long gap is not worth more work); kept here as expected failures.
# The helper is not patched from crowd-city.
KNOWN_DIFFERENCES = [("variable", 30.0, 36.0), ("variable", 32.01, 35.0)]

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg/ffprobe not installed")
needs_helper = pytest.mark.skipif(
    not (box_frames.crowd_repo() / "utils" / "core" / "video_timing.py").is_file(),
    reason="CROWD repo checkout with utils/core/video_timing.py not found (set CROWD_REPO)")


def draw(n: int) -> np.ndarray:
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for b in range(BITS):
        if n >> b & 1:
            r, c = divmod(b, 4)
            img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = 255
    return img


def read_number(frame: np.ndarray) -> int:
    gray = frame.mean(axis=2) if frame.ndim == 3 else frame
    n = 0
    for b in range(BITS):
        r, c = divmod(b, 4)
        cell = gray[r * CELL + 8:(r + 1) * CELL - 8, c * CELL + 8:(c + 1) * CELL - 8]
        if cell.mean() > 127:
            n |= 1 << b
    return n


def write_constant(path: Path) -> None:
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", str(RATE), "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", "-g", "15", str(path)],
        stdin=subprocess.PIPE)
    for n in range(FRAMES):
        proc.stdin.write(draw(n).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


def write_variable(constant: Path, path: Path) -> None:
    # drop the frames of GAP and keep every other frame's timestamp: a gap, as in a variable-rate upload
    keep = f"not(between(n\\,{GAP.start}\\,{GAP.stop - 1}))"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(constant), "-vf", f"select='{keep}'",
                    "-fps_mode", "vfr", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", "-g", "15",
                    str(path)], check=True)


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("videos")
    constant, variable = folder / "constant.mp4", folder / "variable.mp4"
    write_constant(constant)
    write_variable(constant, variable)
    return {"constant": constant, "variable": variable}


def moviepy_numbers(path: Path, start: float, end: float) -> list:
    from moviepy.video.io.VideoFileClip import VideoFileClip
    with VideoFileClip(str(path)) as video:
        clip = video.subclip(start, end)
        return [read_number(f) for f in clip.iter_frames()]


def helper_numbers(path: Path, start: float, count: int) -> list:
    with box_frames.BoxFrames(str(path)) as frames:
        return [read_number(f) for _, f in frames.rows(start, range(1, count + 1))]


def old_way_numbers(path: Path, start: float, count: int) -> list:
    """The way the earlier clips were cut: OpenCV's average rate and a seek by frame number."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = []
    for k in range(1, count + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)) + k - 1)
        ok, frame = cap.read()
        out.append(read_number(frame) if ok else -1)
    cap.release()
    return out


@needs_ffmpeg
@needs_helper
@pytest.mark.parametrize("kind", ["constant", "variable"])
@pytest.mark.parametrize("start,end", SEGMENTS)
def test_every_row_matches_moviepy(videos, kind, start, end):
    truth = moviepy_numbers(videos[kind], start, end)
    assert truth, "MoviePy gave no frames"
    assert helper_numbers(videos[kind], start, len(truth)) == truth


@needs_ffmpeg
@needs_helper
def test_variable_rate_video_is_variable(videos):
    vt = box_frames.timing()
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=avg_frame_rate", "-of", "default=nw=1:nk=1", str(videos["variable"])],
                         capture_output=True, text=True).stdout.strip()
    assert abs(vt.clip_fps(str(videos["variable"])) - RATE) < 1e-6
    assert abs(vt.parse_rate(out) - RATE) > 0.1  # the average differs from r


@needs_ffmpeg
@needs_helper
def test_old_way_fails_on_variable_rate(videos):
    start, end = 30.0, 36.0  # the gap is inside this segment
    truth = moviepy_numbers(videos["variable"], start, end)
    assert old_way_numbers(videos["variable"], start, len(truth)) != truth


@needs_helper
def test_remote_source_needs_a_rate():
    with pytest.raises(ValueError):
        box_frames.exact_rate("https://example.invalid/v/tue4/files/x.mp4")
    assert box_frames.exact_rate("https://example.invalid/v/tue4/files/x.mp4", 29.97) == 29.97


@needs_helper
def test_frame_count_in_split_part():
    rate = 30000 / 1001
    # a part starting where the old file started keeps its counts
    assert box_frames.frame_count_in_part(120, 100.0, 100.0, rate) == 120
    vt = box_frames.timing()
    shift = vt.first_frame_at(130.0, rate) - vt.first_frame_at(100.0, rate)
    assert box_frames.frame_count_in_part(shift + 1, 100.0, 130.0, rate) == 1


@needs_ffmpeg
@needs_helper
@pytest.mark.xfail(strict=True, reason="helper differs from MoviePy here; reported, not patched from crowd-city")
@pytest.mark.parametrize("kind,start,end", KNOWN_DIFFERENCES)
def test_known_differences_from_moviepy(videos, kind, start, end):
    truth = moviepy_numbers(videos[kind], start, end)
    assert helper_numbers(videos[kind], start, len(truth)) == truth

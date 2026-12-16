"""Produce, cache and reuse per-track road-surface timelines for one segment."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl
import requests

from utils.core.custom_logger import CustomLogger
from utils.segmentation.camera_shift import CAMERA_SHIFT_HZ, FRAME_HEIGHT, FRAME_WIDTH, background_shift
from utils.segmentation.frames import (
    FrameClock,
    FrameWindow,
    RemoteCredentials,
    WindowReadError,
    extract_window_frames,
    probe_video_fps,
    resolve_video_url,
)
from utils.segmentation.segformer import SurfaceSegmenter
from utils.segmentation.store import (
    SegmentationSettings,
    SurfaceStore,
    canonical_track_id,
    track_signature,
)
from utils.segmentation.surface import (
    DEFAULT_FOOTPOINT_BAND_FRACTION,
    DEFAULT_FOOTPOINT_WIDTH_FRACTION,
    DEFAULT_MINIMUM_CONFIDENCE,
    SurfaceSample,
    sample_surface,
    surface_timeline,
    transition_brackets,
)


logger = CustomLogger(__name__)

# Windows closer together than this are decoded as one ffmpeg call, because a
# seek costs more than a second of extra decoding.
WINDOW_MERGE_GAP_SECONDS = 2.0
# Extra footage kept before and after a track so the approach to the kerb and
# the arrival at the far side are both visible.
WINDOW_PADDING_SECONDS = 2.0
# A tracker id can be reused for an unrelated object much later in the same
# video. A gap this large within one track's own frames is treated as such a
# reuse rather than a continuous presence, so its span is not stretched across
# the gap; splitting on it keeps a single stale id from producing an
# hours-long decode window.
TRACK_SPAN_GAP_SECONDS = 2.0
# Longest single ffmpeg window, applied after splitting and merging. Decoding
# a much longer one at once risks an ffmpeg timeout and holding gigabytes of
# raw frames in memory. A longer merged window is cut into consecutive pieces
# of at most this length rather than dropped: in a busy street the spans of
# many pedestrians crossing one after another chain into one long window, and
# dropping it lost every crossing in it (on one reviewed Chinese segment, 16
# of the 20 crossers YOLO detected but the rule missed).
MAXIMUM_WINDOW_SECONDS = 120.0
# Widen each refinement bracket slightly so the transition cannot sit exactly
# on its edge and be missed by rounding.
BRACKET_PADDING_SECONDS = 0.25


@dataclass
class SegmentRequest:
    """One detection segment whose crossing tracks need surface labels."""

    stem: str
    video_id: str
    start_seconds: float
    # Rate of the frame-count clock the tracks are on (after processing_fps).
    detection_fps: float
    tracks: Dict[str, pl.DataFrame]
    # Source rate as written in the file name, rounded to an integer.
    source_fps: float = 0.0
    # Source frame the processing_fps resampling grid is anchored to.
    first_source_frame: int = 0
    # A local video file to read instead of resolving video_id on the file
    # server, e.g. the exported Waymo camera videos used for calibration.
    video_path: Optional[str] = None
    # frame-count of the segment's first frame: CROWD_FIRST_FRAME_NUMBER (1)
    # for CROWD detection files, 0 for the Waymo tracks.
    first_frame_number: int = 0


class SegmentationPipeline:
    """Fill the surface store on demand and serve timelines from it."""

    def __init__(
        self,
        store: SurfaceStore,
        segmenter: SurfaceSegmenter,
        settings: SegmentationSettings,
        credentials: Optional[RemoteCredentials] = None,
        coarse_hz: float = 1.0,
        refine_hz: float = 4.0,
        band_fraction: float = DEFAULT_FOOTPOINT_BAND_FRACTION,
        width_fraction: float = DEFAULT_FOOTPOINT_WIDTH_FRACTION,
        minimum_confidence: float = DEFAULT_MINIMUM_CONFIDENCE,
    ) -> None:
        self.store = store
        self.segmenter = segmenter
        self.settings = settings
        self.credentials = credentials
        self.coarse_hz = float(coarse_hz)
        self.refine_hz = float(refine_hz)
        self.band_fraction = float(band_fraction)
        self.width_fraction = float(width_fraction)
        self.minimum_confidence = float(minimum_confidence)
        self._session: Optional[requests.Session] = None
        # Several segments may be processed at once from worker threads: the
        # lock guards shared counters and caches, the GPU lock serialises the
        # model, and network reads run concurrently.
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._unresolved: set[str] = set()
        self._video_fps: Dict[str, Optional[float]] = {}
        self.statistics: Dict[str, int] = {
            "segments_reused": 0,
            "segments_segmented": 0,
            "segments_failed": 0,
            "tracks_reused": 0,
            "tracks_segmented": 0,
            "frames_coarse": 0,
            "frames_refine": 0,
            "frames_segmented": 0,
            "videos_unresolved": 0,
            "videos_fps_unprobed": 0,
            "videos_fps_fractional": 0,
            "windows_split": 0,
            "frames_camera_shift": 0,
            "camera_shift_unreadable": 0,
            "camera_shifts_reused": 0,
            "rejected_turning_camera": 0,
            "rejected_unverifiable": 0,
        }

    # ------------------------------------------------------------------
    # Session handling
    # ------------------------------------------------------------------
    def _http_session(self) -> requests.Session:
        if self._session is None:
            session = requests.Session()
            if self.credentials and self.credentials.username and self.credentials.password:
                session.auth = (self.credentials.username, self.credentials.password)
            session.headers.update({"User-Agent": "crowd-city-segmentation/1.0"})
            self._session = session
        return self._session

    def _count(self, key: str, value: int = 1) -> None:
        with self._lock:
            self.statistics[key] += int(value)

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        close_segmenter = getattr(self.segmenter, "close", None)
        if close_segmenter is not None:
            close_segmenter()

    def _video_source(self, video_id: str) -> Optional[str]:
        with self._lock:
            cached = self.store.cached_url(video_id)
            unresolved = video_id in self._unresolved
        if cached:
            return cached
        if unresolved or self.credentials is None:
            return None
        url = resolve_video_url(
            video_id,
            self.credentials,
            session=self._http_session(),
        )
        if url is None:
            logger.warning(f"Could not locate video {video_id} on the file server.")
            with self._lock:
                self._unresolved.add(video_id)
            self._count("videos_unresolved", 1)
            return None
        with self._lock:
            self.store.store_url(video_id, url)
        return url

    def _clock(self, request: SegmentRequest, source: str) -> Optional[FrameClock]:
        """Return the frame clock of ``request``, probing the video's real rate once."""
        source_fps = float(request.source_fps or request.detection_fps)
        if source_fps <= 0 or request.detection_fps <= 0:
            return None
        with self._lock:
            known = request.video_id in self._video_fps
        if not known:
            probed = probe_video_fps(source, self.credentials)
            if probed is None:
                self._count("videos_fps_unprobed", 1)
                logger.warning(
                    f"Could not probe the frame rate of {request.video_id}; "
                    f"using {source_fps:g} fps from the file name."
                )
            elif abs(probed - source_fps) > 1e-3:
                self._count("videos_fps_fractional", 1)
                logger.debug(
                    f"{request.video_id} runs at {probed:.3f} fps; file name says {source_fps:g}."
                )
            with self._lock:
                self._video_fps[request.video_id] = probed
        with self._lock:
            video_fps = self._video_fps[request.video_id] or source_fps
        return FrameClock.for_segment(
            start_seconds=request.start_seconds,
            video_fps=video_fps,
            source_fps=source_fps,
            detection_fps=float(request.detection_fps),
            first_source_frame=request.first_source_frame,
            first_frame_number=request.first_frame_number,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def timelines(self, request: SegmentRequest) -> Optional[Dict[str, List[SurfaceSample]]]:
        """Return surface samples per track, segmenting only the tracks the store lacks.

        Tracks are matched to the store by their canonical id and the signature
        of their boxes, so labels made for the same boxes by an earlier run, a
        different crossing configuration or crowd-jaywalking are reused, and a
        segment with one new track costs only that track's frames.
        """
        if not request.tracks:
            return {}
        original_ids = {canonical_track_id(key): str(key) for key in request.tracks}
        signatures = {
            canonical_track_id(key): track_signature(track)
            for key, track in request.tracks.items()
        }

        # v4 labels were sampled with frame-count f at start + f / fps. That
        # holds only for tracks counted from 0 (Waymo); CROWD's count from 1,
        # so their v4 labels sit one frame late and are made again.
        stored, legacy = self.store.load_tracks(
            request.stem, self.settings, signatures,
            accept_legacy=request.first_frame_number == 0,
        )
        missing = [track_id for track_id in signatures if track_id not in stored]
        rows = [row for track_rows in stored.values() for row in track_rows]
        self._count("tracks_reused", len(stored))

        extra: Dict[str, object] = {}
        if missing:
            subset = replace(
                request,
                tracks={
                    key: track for key, track in request.tracks.items()
                    if canonical_track_id(key) in missing
                },
            )
            segmented = self._segment_request(subset)
            if segmented is None:
                self._count("segments_failed", 1)
                return None
            samples, clock = segmented
            rows += [sample.as_row() for sample in samples]
            extra = {
                "video_id": request.video_id,
                "start_seconds": float(request.start_seconds),
                "detection_fps": float(request.detection_fps),
                "source_fps": float(request.source_fps or request.detection_fps),
                "video_fps": float(clock.video_fps),
                "first_source_frame": int(request.first_source_frame),
                "first_frame_number": int(request.first_frame_number),
            }
            self._count("tracks_segmented", len(missing))
            self._count("segments_segmented", 1)
        else:
            self._count("segments_reused", 1)

        if missing or legacy:
            # A v4 entry that served this request is rewritten as v5, so the
            # labels become shareable without being segmented again.
            self.store.save_tracks(request.stem, self.settings, signatures, rows, extra=extra)

        samples = [
            SurfaceSample(
                track_id=original_ids[canonical_track_id(row["unique-id"])],
                frame=int(row["frame-count"]),
                video_time_s=float(row["video_time_s"]),
                surface=str(row["surface"]),
                confidence=float(row["confidence"]),
            )
            for row in rows
            if canonical_track_id(row["unique-id"]) in original_ids
        ]
        return surface_timeline(samples)

    def camera_shift(self, request: SegmentRequest, first_frame: float, last_frame: float) -> Optional[float]:
        """Return how far the background slides sideways between two detection frames.

        In image widths (see utils/segmentation/camera_shift.py), or None when
        the video cannot be read. A result is stored per segment, so a window
        is streamed only once across reruns and later steps.
        """
        key = f"{first_frame:.0f}-{last_frame:.0f}@{CAMERA_SHIFT_HZ:g}hz-{FRAME_WIDTH}x{FRAME_HEIGHT}"
        with self._lock:
            stored = self.store.camera_shifts(request.stem).get(key)
        if stored is not None:
            self._count("camera_shifts_reused", 1)
            return stored
        source = request.video_path or self._video_source(request.video_id)
        if source is None:
            return None
        clock = self._clock(request, source)
        if clock is None:
            return None
        start, end = clock.seconds(first_frame), clock.seconds(last_frame)
        if end <= start:
            return 0.0
        try:
            frames = extract_window_frames(
                source,
                FrameWindow(start_seconds=start, duration_seconds=end - start),
                CAMERA_SHIFT_HZ,
                FRAME_WIDTH,
                FRAME_HEIGHT,
                credentials=self.credentials,
            )
        except WindowReadError as error:
            logger.warning(f"Could not read the camera motion of {request.stem}: {error}")
            return None
        self._count("frames_camera_shift", int(len(frames)))
        shift = background_shift(frames)
        with self._lock:
            self.store.store_camera_shift(request.stem, key, shift)
        return shift

    # ------------------------------------------------------------------
    # Segmentation
    # ------------------------------------------------------------------
    def _segment_request(
        self,
        request: SegmentRequest,
    ) -> Optional[Tuple[List[SurfaceSample], FrameClock]]:
        """Locate each track's road entry and exit, segmenting as little as possible.

        Nothing downstream needs a surface label for every frame. The crossing
        speed needs the frames between road entry and road exit, and the
        hesitation time needs the moment of road entry and nothing after it.
        So a coarse pass establishes the shape of each track, and a second
        pass looks only inside the brackets where a transition must lie.
        """
        source = request.video_path or self._video_source(request.video_id)
        if source is None:
            return None

        boxes = self._boxes_by_track(request)
        if not boxes:
            return None

        clock = self._clock(request, source)
        if clock is None:
            return None

        coarse_windows = self._merged_windows(request, boxes, clock)
        if not coarse_windows:
            return None

        samples, frames_read = self._sample_windows(
            source, coarse_windows, self.coarse_hz, boxes, clock,
        )
        self._count("frames_coarse", frames_read)

        refine_windows = self._refinement_windows(samples, clock)
        if refine_windows:
            refined, frames_read = self._sample_windows(
                source, refine_windows, self.refine_hz, boxes, clock,
            )
            samples.extend(refined)
            self._count("frames_refine", frames_read)

        return samples, clock

    def _refinement_windows(
        self,
        samples: List[SurfaceSample],
        clock: FrameClock,
    ) -> List[FrameWindow]:
        """Return the short spans that must be looked at more closely.

        One span per transition per track, merged across tracks so that
        pedestrians crossing at the same moment share the same decoded frames.
        """
        spans: List[Tuple[float, float]] = []
        for track_samples in surface_timeline(samples).values():
            entry, exit_bracket = transition_brackets(
                [sample.frame for sample in track_samples],
                [sample.surface for sample in track_samples],
            )
            for bracket in (entry, exit_bracket):
                if bracket is None:
                    continue
                low, high = bracket
                start = clock.seconds(low)
                end = clock.seconds(high)
                spans.append(
                    (
                        max(0.0, start - BRACKET_PADDING_SECONDS),
                        end + BRACKET_PADDING_SECONDS,
                    )
                )

        return self._merge_spans(spans)

    def _sample_windows(
        self,
        source: str,
        windows: Sequence[FrameWindow],
        cadence_hz: float,
        boxes: Dict[str, Tuple[np.ndarray, Dict[int, Tuple[float, float, float, float]]]],
        clock: FrameClock,
    ) -> Tuple[List[SurfaceSample], int]:
        """Decode, segment and read the footpoint surface over ``windows``."""
        samples: List[SurfaceSample] = []
        frame_total = 0
        tolerance = clock.frames_per_second / (2.0 * cadence_hz)

        for window in windows:
            # Sample on a fixed grid of video time (multiples of 1 / cadence_hz)
            # rather than from wherever the merged window happens to start.
            # A window's start depends on which other tracks share it, so
            # without this, adding or removing one candidate moves every
            # sample of its neighbours and can tip a borderline track over a
            # threshold (a confirmed Paris crossing was lost this way).
            grid_start = math.floor(window.start_seconds * cadence_hz) / cadence_hz
            window = FrameWindow(
                start_seconds=grid_start,
                duration_seconds=window.start_seconds + window.duration_seconds - grid_start,
            )
            frames = extract_window_frames(
                source,
                window,
                cadence_hz,
                self.segmenter.input_width,
                self.segmenter.input_height,
                credentials=self.credentials,
            )
            if len(frames) == 0:
                continue

            with self._gpu_lock:
                labels, confidence = self.segmenter.segment(frames)
            frame_total += int(len(frames))
            self._count("frames_segmented", int(len(frames)))

            for offset in range(len(frames)):
                video_time = window.start_seconds + offset / cadence_hz
                detection_frame = clock.frame(video_time)
                for track_id, (track_frames, geometry) in boxes.items():
                    matched = self._nearest_frame(
                        track_frames,
                        detection_frame,
                        tolerance=tolerance,
                    )
                    if matched is None:
                        continue
                    x_center, y_center, width, height = geometry[matched]
                    surface, score = sample_surface(
                        labels[offset],
                        confidence[offset],
                        x_center,
                        y_center,
                        width,
                        height,
                        band_fraction=self.band_fraction,
                        width_fraction=self.width_fraction,
                        minimum_confidence=self.minimum_confidence,
                    )
                    samples.append(
                        SurfaceSample(
                            track_id=track_id,
                            frame=int(track_frames[matched]),
                            video_time_s=float(video_time),
                            surface=surface,
                            confidence=float(score),
                        )
                    )

        return samples, frame_total

    @staticmethod
    def _boxes_by_track(
        request: SegmentRequest,
    ) -> Dict[str, Tuple[np.ndarray, Dict[int, Tuple[float, float, float, float]]]]:
        """Index each track's bounding boxes by frame."""
        required = {"frame-count", "x-center", "y-center", "width", "height"}
        boxes: Dict[str, Tuple[np.ndarray, Dict[int, Tuple[float, float, float, float]]]] = {}

        for track_id, track in request.tracks.items():
            if track is None or track.height == 0:
                continue
            if not required.issubset(set(track.columns)):
                continue
            ordered = track.sort("frame-count")
            frames = (
                ordered.get_column("frame-count")
                .cast(pl.Int64, strict=False)
                .to_numpy()
            )
            geometry: Dict[int, Tuple[float, float, float, float]] = {}
            for index, row in enumerate(
                ordered.select(
                    ["x-center", "y-center", "width", "height"]
                ).iter_rows()
            ):
                try:
                    geometry[index] = (
                        float(row[0]),
                        float(row[1]),
                        float(row[2]),
                        float(row[3]),
                    )
                except (TypeError, ValueError):
                    continue
            if geometry:
                boxes[str(track_id)] = (frames, geometry)

        return boxes

    def _merged_windows(
        self,
        request: SegmentRequest,
        boxes: Dict[str, Tuple[np.ndarray, Dict[int, Tuple[float, float, float, float]]]],
        clock: FrameClock,
    ) -> List[FrameWindow]:
        """Collapse the tracks' time spans into as few ffmpeg calls as possible."""
        gap_frames = max(1, int(round(TRACK_SPAN_GAP_SECONDS * clock.frames_per_second)))
        spans: List[Tuple[float, float]] = []
        for frames, _ in boxes.values():
            if frames.size == 0:
                continue
            ordered = np.sort(frames)
            run_start = ordered[0]
            run_end = ordered[0]
            for value in ordered[1:]:
                if value - run_end > gap_frames:
                    # A gap this large means the id was reused for something
                    # else in between, so the run ends here rather than
                    # stretching the span across the gap.
                    start = clock.seconds(run_start)
                    end = clock.seconds(run_end)
                    spans.append(
                        (
                            max(0.0, start - WINDOW_PADDING_SECONDS),
                            end + WINDOW_PADDING_SECONDS,
                        )
                    )
                    run_start = value
                run_end = value
            start = clock.seconds(run_start)
            end = clock.seconds(run_end)
            spans.append(
                (
                    max(0.0, start - WINDOW_PADDING_SECONDS),
                    end + WINDOW_PADDING_SECONDS,
                )
            )

        windows = self._merge_spans(spans)
        kept: List[FrameWindow] = []
        for window in windows:
            if window.duration_seconds <= MAXIMUM_WINDOW_SECONDS:
                kept.append(window)
                continue
            pieces = int(math.ceil(window.duration_seconds / MAXIMUM_WINDOW_SECONDS))
            length = window.duration_seconds / pieces
            kept.extend(
                FrameWindow(start_seconds=window.start_seconds + index * length, duration_seconds=length)
                for index in range(pieces)
            )
            self._count("windows_split", 1)
        return kept

    @staticmethod
    def _merge_spans(spans: List[Tuple[float, float]]) -> List[FrameWindow]:
        """Collapse overlapping or nearly adjacent time spans into windows."""
        if not spans:
            return []

        spans = sorted(spans)
        merged: List[List[float]] = [list(spans[0])]
        for start, end in spans[1:]:
            if start - merged[-1][1] <= WINDOW_MERGE_GAP_SECONDS:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])

        return [
            FrameWindow(start_seconds=start, duration_seconds=end - start)
            for start, end in merged
            if end > start
        ]

    @staticmethod
    def _nearest_frame(
        frames: np.ndarray,
        target: float,
        tolerance: float,
    ) -> Optional[int]:
        """Return the index of the track row closest to ``target``, if close enough."""
        if frames.size == 0:
            return None
        position = int(np.searchsorted(frames, target))
        candidates = [index for index in (position - 1, position) if 0 <= index < frames.size]
        if not candidates:
            return None
        best = min(candidates, key=lambda index: abs(float(frames[index]) - target))
        if abs(float(frames[best]) - target) > max(float(tolerance), 1.0):
            return None
        return best

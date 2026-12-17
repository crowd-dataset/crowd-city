"""Step frequency and rider share of every person track of a segment, from its detection file.

The segment is read as the crossing analysis reads it: confidence filter, duration limit, pieces of a track joined.
Times come from the CROWD timing helper (utils/core/box_frames.py) at the video's exact frame rate.
"""
import hashlib

import numpy as np
import polars as pl

from utils.analytics import csv_parallel
from utils.core import box_frames
from utils.crossing.track_joining import join_track_pieces
from utils.step_frequency.spectrum import MINIMUM_ROWS, spectral_features, step_frequency

MINIMUM_CONFIDENCE = 0.7
MINIMUM_SECONDS = 3.0          # shorter tracks are kept only if the person crosses the road
RIDER_OVERLAP = 0.30           # a person rides if a bicycle or motorcycle box covers this share of the smaller box
PERSON, BICYCLE, MOTORCYCLE = 0, 1, 3
CLASSES = {0: "person", 1: "bicycle", 3: "motorcycle", 2: "car", 5: "bus", 7: "truck"}
SAMPLED = (2, 5, 7)            # vehicles: a random sample per segment, as tracks without a gait
SAMPLE_SIZE = 20
COLUMNS = ["track", "cls", "rule_d", "selected", "dur_s", "rows", "med_h", "med_aspect", "vx", "vy", "conf",
           "rider_share", "rider_moto", "cad_v1", "q_v1", "octave", "f1", "p1", "f2", "p2", "f3", "p3", "pmed",
           "p_half", "p_double", "edge_lo", "edge_hi", "peak_raw"]
BOX = ["x-center", "y-center", "width", "height"]


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def read_segment(path, duration, name_fps):
    """Detections of a segment with the confidence filter and the duration limit of the crossing analysis."""
    before = csv_parallel._WORKER_MIN_CONFIDENCE
    csv_parallel._WORKER_MIN_CONFIDENCE = MINIMUM_CONFIDENCE
    try:
        detections = csv_parallel._read_confidence_filtered(str(path))
    finally:
        csv_parallel._WORKER_MIN_CONFIDENCE = before
    if duration:
        detections = csv_parallel._limit_detection_duration(detections, float(duration), name_fps)
    return detections


def _boxes_by_frame(d, classes):
    part = d[d["yolo-id"].isin(classes)]
    return {frame: g[BOX].to_numpy(float) for frame, g in part.groupby("frame-count")}


def _overlap(a, others):
    """Intersection of box a with each other box, as a share of the smaller of the two."""
    ax0, ax1, ay0, ay1 = a[0] - a[2] / 2, a[0] + a[2] / 2, a[1] - a[3] / 2, a[1] + a[3] / 2
    bx0, bx1 = others[:, 0] - others[:, 2] / 2, others[:, 0] + others[:, 2] / 2
    by0, by1 = others[:, 1] - others[:, 3] / 2, others[:, 1] + others[:, 3] / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    return iw * ih / np.maximum(np.minimum(a[2] * a[3], others[:, 2] * others[:, 3]), 1e-12)


def _riding_share(frames, boxes, vehicles):
    hits = sum((_overlap(box, vehicles[f]) >= RIDER_OVERLAP).any() for f, box in zip(frames, boxes) if f in vehicles)
    return hits / len(frames)


def segment_tracks(detections, stem, rate, crossed=(), selected=(), classes=(PERSON, BICYCLE, MOTORCYCLE),
                   spectra=None):
    """Rows (COLUMNS) of the tracks of a segment of at least MINIMUM_SECONDS, and of every person who crosses.

    detections: from read_segment(); rate: exact frame rate; crossed: track ids the box rule counted as crossings;
    selected: ids the road rule picked. spectra: a dict that receives the spectra of a random 1 % of the tracks."""
    if detections.height == 0:
        return []
    timing = box_frames.timing()
    crossed, selected = {str(x) for x in crossed}, {str(x) for x in selected}
    d = join_track_pieces(detections, float(stem.rsplit("_", 1)[1])).filter(
        pl.col("yolo-id").is_in(sorted({*classes, BICYCLE, MOTORCYCLE}))).to_pandas()
    riders, motorcycles = _boxes_by_frame(d, (BICYCLE, MOTORCYCLE)), _boxes_by_frame(d, (MOTORCYCLE,))
    groups = []
    for (cls, track), g in d.groupby(["yolo-id", "unique-id"]):
        if cls not in classes:
            continue
        g = g.sort_values("frame-count").drop_duplicates("frame-count")
        frames = g["frame-count"].to_numpy(float)
        if len(frames) < 2:
            continue
        seconds = float(timing.detection_time(0.0, frames[-1], rate) - timing.detection_time(0.0, frames[0], rate))
        track = str(track)
        if seconds < MINIMUM_SECONDS and not (cls == PERSON and (track in crossed or track in selected)):
            continue
        groups.append((int(cls), track, g, frames, seconds))
    rng = np.random.default_rng(seed_of(stem))
    for cls in (c for c in SAMPLED if c in classes):
        mine = [x for x in groups if x[0] == cls]
        if len(mine) > SAMPLE_SIZE:
            keep = set(rng.choice(len(mine), SAMPLE_SIZE, replace=False).tolist())
            drop = {id(x) for j, x in enumerate(mine) if j not in keep}
            groups = [x for x in groups if id(x) not in drop]
    rows = []
    for cls, track, g, frames, seconds in groups:
        t = np.array([timing.detection_time(0.0, x, rate) for x in frames])
        h, w = g.height.to_numpy(float), g.width.to_numpy(float)
        x, y = g["x-center"].to_numpy(float), g["y-center"].to_numpy(float)
        record = {"track": track, "cls": CLASSES[cls], "rule_d": int(track in crossed),
                  "selected": int(track in selected), "dur_s": round(seconds, 3), "rows": len(t),
                  "med_h": round(float(np.median(h)), 4),
                  "med_aspect": round(float(np.median(w / np.maximum(h, 1e-6))), 4),
                  "vx": float(np.polyfit(t, x, 1)[0]) if len(t) > 2 else np.nan,
                  "vy": float(np.polyfit(t, y, 1)[0]) if len(t) > 2 else np.nan,
                  "conf": float(g.confidence.astype(float).mean()) if "confidence" in g else np.nan,
                  "rider_share": np.nan, "rider_moto": np.nan, "cad_v1": np.nan, "q_v1": 0.0}
        if cls == PERSON:
            boxes = g[BOX].to_numpy(float)
            record["rider_share"] = _riding_share(frames, boxes, riders)
            record["rider_moto"] = _riding_share(frames, boxes, motorcycles)
        if len(t) >= MINIMUM_ROWS:
            record["cad_v1"], record["q_v1"] = step_frequency(t, w, h, rate)
            features, full = spectral_features(t, w, h, rate)
            record.update(features)
            if spectra is not None and seed_of(stem, track, "spec") % 100 == 0:
                spectra[f"{cls}_{track}"] = full
        row = [record.get(c, np.nan) for c in COLUMNS]
        rows.append([None if isinstance(v, float) and not np.isfinite(v) else
                     (round(v, 5) if isinstance(v, float) else v) for v in row])
    return rows

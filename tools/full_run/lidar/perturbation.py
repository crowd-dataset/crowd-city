"""Perturb the box rows of a whole video and re-run the frozen speed model end to end.

Perturbations (all person tracks of the video at once; non-person rows, which carry the scene-motion reference, are
never touched, so the camera's motion is unchanged):
  mult f  : every pedestrian's own lateral image motion x f. Own motion = slope of the scene-compensated x path
            (robust line, exactly as track_features computes compensated_raw), so x_row += (f-1) * s_own * (t - t0).
            Detection noise and the camera's contribution are left as they are; frames are not re-timed.
  add dv  : every pedestrian's own lateral speed + dv m/s (in the direction of its own motion), converted to image
            units with the model's own stature assumption (1.70 m) and the track's median box height:
            x_row += sign(s_own) * dv * h_med / (1.70 * aspect) * (t - t0).
  cum f   : as mult, but the added motion follows the smoothed compensated path itself, not its straight line
            (check of the straight-line choice).
  height k: every person box height x k (stature check; waymo_calibration.py's whole-video scenario at box level).
  solo f  : only the one track's own motion x f, the rest of the video unchanged (the within-video comparison).
Then: scene profile (unchanged), track_features, apply_source_context (medians/percentile recomputed over the
perturbed video), frozen production model.
"""
from __future__ import annotations

import sys
from pathlib import Path
import math
from dataclasses import replace
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402,F401
import utils.crossing.metrics as M  # noqa: E402

H_M = M.DEFAULT_PERSON_HEIGHT_M


def own_motion(rows: Sequence[M.BBoxRow], fps: float, profile: M.SceneMotionProfile):
    """(own compensated x slope per s, t0 frame, median smoothed height, frames, compensated path) or None."""
    cleaned = M.clean_track(rows, fps)
    if len(cleaned) < 2:
        return None
    frames = np.asarray([r.frame for r in cleaned], float)
    sm = M.window_frames(M.FEATURE_TIME_WINDOWS_SECONDS["smoothing"], fps, odd=True)
    x = M.rolling_median(np.asarray([r.x for r in cleaned], float), sm)
    h = np.maximum(M.rolling_median(np.asarray([r.height for r in cleaned], float), sm), 0.001)
    t = (frames - frames[0]) / fps
    if t[-1] <= 0:
        return None
    sc = np.asarray([profile.rate_at((a + b) / 2.0)[0] for a, b in zip(frames, frames[1:])], float)
    cx = np.concatenate([[x[0]], x[0] + np.cumsum(np.diff(x) - sc * np.diff(t))])
    s, _, _, _ = M.robust_line(t, cx)
    return s, frames[0], float(np.median(h)), frames, cx - cx[0]


def perturb_tracks(tracks: Dict[str, List[M.BBoxRow]], fps: float, aspect: float, profile, kind: str, val: float):
    if kind == "none":
        return tracks
    out = {}
    for tid, rows in tracks.items():
        if kind == "height":
            out[tid] = [replace(r, height=r.height * val) for r in rows]
            continue
        om = own_motion(rows, fps, profile)
        if om is None:
            out[tid] = rows
            continue
        s, f0, hmed, fr, path = om
        if kind == "mult":
            out[tid] = [replace(r, x=r.x + (val - 1.0) * s * (r.frame - f0) / fps) for r in rows]
        elif kind == "add":
            ds = math.copysign(1.0, s) * val * hmed / (H_M * aspect) if s != 0 else 0.0
            out[tid] = [replace(r, x=r.x + ds * (r.frame - f0) / fps) for r in rows]
        elif kind == "cum":
            add = (val - 1.0) * np.interp([r.frame for r in rows], fr, path)
            out[tid] = [replace(r, x=r.x + float(a)) for r, a in zip(rows, add)]
        else:
            raise ValueError(kind)
    return out


def video_estimates(rows: Sequence[M.BBoxRow], fps: float, aspect: float, source_id: str, perturbations,
                    want=None, track_override=None, solo=(0.95, 1.05)):
    """rows: all box rows of the video (already confidence-filtered as the pipeline does).
    perturbations: list of (kind, value). want: track ids to return (None = all).
    track_override: optional dict tid -> rows used instead of the grouped person rows (pipeline trimming).
    Returns {(kind, value): {tid: (estimate or nan, status, feature vector)}}."""
    person = M.group_tracks(r for r in rows if r.class_id == M.PERSON_CLASS_ID)
    if track_override:
        person.update(track_override)
    profile = M.build_scene_motion_profile(rows, float(fps))
    fn = [str(v) for v in M._SPEED_MODEL["feature_names"]]
    res = {}
    for kind, val in perturbations:
        tr = perturb_tracks(person, fps, aspect, profile, kind, val)
        feats = M.contextual_track_features(tr, float(fps), source_id, aspect, profile)
        out = {}
        for tid in (want if want is not None else feats):
            f = feats.get(tid)
            if f is None:
                out[tid] = (np.nan, "no_features", None)
                continue
            p = M._predict_metric_speed(f, M._SPEED_MODEL)
            est = p.get("estimated_speed_mps")
            vec = [float(getattr(f, k)) for k in fn]
            out[tid] = (float(est) if est is not None else np.nan, str(p.get("speed_status")), vec)
        res[(kind, val)] = out
    # solo: only the one track's own motion x f; every other track as it is; context recomputed (within-video shift)
    if solo:
        base = {t: M.track_features(r, float(fps), source_id, aspect, profile) for t, r in person.items()}
        base = {t: f for t, f in base.items() if f is not None}
        for val in solo:
            out = {}
            for tid in (want if want is not None else list(base)):
                if tid not in base:
                    out[tid] = (np.nan, "no_features", None)
                    continue
                pt = perturb_tracks({tid: person[tid]}, fps, aspect, profile, "mult", val)[tid]
                f1 = M.track_features(pt, float(fps), source_id, aspect, profile)
                d = {t: replace(f) for t, f in base.items()}
                if f1 is None:
                    out[tid] = (np.nan, "no_features", None)
                    continue
                d[tid] = f1
                f = M.apply_source_context(d)[tid]
                p = M._predict_metric_speed(f, M._SPEED_MODEL)
                est = p.get("estimated_speed_mps")
                out[tid] = (float(est) if est is not None else np.nan, str(p.get("speed_status")),
                            [float(getattr(f, k)) for k in fn])
            res[("solo", val)] = out
    return res


PERTURBATIONS = [("none", 1.0)] + [("mult", f) for f in (0.90, 0.95, 1.05, 1.10)] + \
                [("add", d) for d in (-0.10, -0.05, 0.05, 0.10)]
CHECKS = [("cum", 0.95), ("cum", 1.05), ("height", 0.95), ("height", 1.05)]

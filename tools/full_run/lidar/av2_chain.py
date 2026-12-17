"""Argoverse 2 as second lidar ground truth: the chained stages after av2_list.py, under RUN/argoverse2.
Stages (each idempotent per log, so an eviction resumes):
  prep   fetch the front-centre image nearest each annotated sweep (10 Hz), write the 10 Hz video, the projected-
         cuboid reference boxes (full frame and central 3:2 window) with the position-based reference speed, and
         per-frame ego speed / yaw rate
  track  YOLO11x + BoT-SORT exactly as the Waymo copy (speed_estimation_harness.mode_track_video, CPU)
  window re-express our detections in the 3:2 window
  pick   CROWD detector picks, strict association, Waymo reference target, deployed frozen model, step frequency v1
         (full / window; IoU threshold as is and lowered by 0.1)
  r20    for logs with picked associated tracks: all front-centre images (20 Hz), video, tracking, same pedestrians
  waymo  position-based reference on the Waymo copy against its label velocity
Usage: python av2_chain.py STAGE [WORKERS]"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, RUN  # noqa: E402


B = "https://argoverse.s3.us-east-1.amazonaws.com/datasets/av2/sensor"
E = RUN / "argoverse2"
META, IMG, SEQ = E / "meta", E / "img", E / "seq"
WAYMO = RUN / "waymo_processed"
PIPE_MODEL = INPUTS / "lidar/waymo/crowd_waymo_pipeline_model.json"
WIN_H = 1033  # central 3:2 window of the 1550 px wide frame
Q_V1, MIN_S, MIN_H = 9.809912655253058, 3.0, 0.08  # step frequency v1


def log_(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def get(url, tries=6):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(3 * (t + 1))


def quat_R(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def listing():
    L = pd.read_csv(E / "listing.csv")
    return L[L.ped_tracks_front_3s > 0]


# ----------------------------------------------------------------------------------------------------------- prep
def poses(m):
    p = pd.read_feather(m / "city_SE3_egovehicle.feather").sort_values("timestamp_ns")
    return p.timestamp_ns.to_numpy(), p


def pose_at(ts_arr, p, t):
    i = int(np.argmin(np.abs(ts_arr - t)))
    r = p.iloc[i]
    return quat_R(r.qw, r.qx, r.qy, r.qz), np.array([r.tx_m, r.ty_m, r.tz_m])


def window_top(cy, H):
    return float(min(max(cy - WIN_H / 2, 0.0), H - WIN_H))


def to_window(x, y, w, h, W, H, top):
    """Normalised full-frame box -> normalised window box (clipped); None when < half of it lies inside."""
    le, r, t, b = (x - w / 2) * W, (x + w / 2) * W, (y - h / 2) * H, (y + h / 2) * H
    t2, b2 = max(t, top), min(b, top + WIN_H)
    l2, r2 = max(le, 0.0), min(r, W)
    if b2 <= t2 or r2 <= l2 or (b2 - t2) * (r2 - l2) < 0.5 * (b - t) * (r - le):
        return None
    return ((l2 + r2) / 2 / W, ((t2 + b2) / 2 - top) / WIN_H, (r2 - l2) / W, (b2 - t2) / WIN_H)


def prep_log(args):
    split, log, rate = args
    m, img, out = META / split / log, IMG / log, SEQ / f"r{rate}" / log
    done = out / "PREP_DONE"
    if done.exists():
        return log, "skip"
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    img.mkdir(parents=True, exist_ok=True)
    keys = pd.read_csv(m / "front_center_images.csv").key.tolist()
    its = np.array(sorted(int(k.rsplit("/", 1)[1].split(".")[0]) for k in keys))
    a = pd.read_feather(m / "annotations.feather")
    sweeps = np.array(sorted(a.timestamp_ns.unique()))
    if rate == 10:
        frames = [int(its[np.argmin(np.abs(its - s))]) for s in sweeps]
    else:
        frames = [int(t) for t in its if sweeps.min() - 50_000_000 <= t <= sweeps.max() + 50_000_000]
    need = [t for t in sorted(set(frames)) if not (img / f"{t}.jpg").exists()]
    with ThreadPoolExecutor(12) as ex:
        for t, data in zip(need, ex.map(lambda t: get(f"{B}/{split}/{log}/sensors/cameras/ring_front_center/{t}.jpg"),
                                        need)):
            (img / f"{t}.jpg.part").write_bytes(data)
            os.replace(img / f"{t}.jpg.part", img / f"{t}.jpg")
    K = pd.read_feather(m / "intrinsics.feather").set_index("sensor_name").loc["ring_front_center"]
    ext = pd.read_feather(m / "egovehicle_SE3_sensor.feather").set_index("sensor_name").loc["ring_front_center"]
    W, H = int(K.width_px), int(K.height_px)
    top = window_top(float(K.cy_px), H)
    vw = cv2.VideoWriter(str(out / "av2_front.partial.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), float(rate), (W, H))
    for t in frames:
        im = cv2.imread(str(img / f"{t}.jpg"))
        vw.write(im)
    vw.release()
    os.replace(out / "av2_front.partial.mp4", out / "av2_front.mp4")
    pd.DataFrame({"frame-count": range(len(frames)), "image_ts_ns": frames}).to_csv(out / "frames.csv", index=False)
    meta = {"split": split, "log": log, "W": W, "H": H, "cy": float(K.cy_px), "window_top": top, "rate": rate,
            "frames": len(frames)}
    if rate == 10:
        Rs, tsn = quat_R(ext.qw, ext.qx, ext.qy, ext.qz), np.array([ext.tx_m, ext.ty_m, ext.tz_m])
        pts, pdf = poses(m)
        # ego speed and yaw rate per frame (city frame, central difference over +-0.5 s)
        ego = []
        for i, s in enumerate(sweeps):
            j0 = int(np.argmin(np.abs(pts - (s - 5e8))))
            j1 = int(np.argmin(np.abs(pts - (s + 5e8))))
            r0, r1 = pdf.iloc[j0], pdf.iloc[j1]
            dt = (r1.timestamp_ns - r0.timestamp_ns) / 1e9
            sp = math.hypot(r1.tx_m - r0.tx_m, r1.ty_m - r0.ty_m) / dt if dt > 0 else np.nan
            y0 = math.atan2(2 * (r0.qw * r0.qz + r0.qx * r0.qy), 1 - 2 * (r0.qy ** 2 + r0.qz ** 2))
            y1 = math.atan2(2 * (r1.qw * r1.qz + r1.qx * r1.qy), 1 - 2 * (r1.qy ** 2 + r1.qz ** 2))
            dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
            ego.append({"frame-count": i, "ego_speed_mps": sp, "ego_yaw_rate_dps": math.degrees(dy / dt) if dt > 0
                        else np.nan})
        pd.DataFrame(ego).to_csv(out / "ego.csv", index=False)
        p = a[a.category == "PEDESTRIAN"].copy()
        sidx = {int(s): i for i, s in enumerate(sweeps)}
        # city-frame centre per cuboid (at its lidar time)
        cityxy = []
        for r in p.itertuples():
            Rc, tc = pose_at(pts, pdf, r.timestamp_ns)
            cityxy.append(Rc @ np.array([r.tx_m, r.ty_m, r.tz_m]) + tc)
        p["cx"], p["cy_"], p["cz"] = [c[0] for c in cityxy], [c[1] for c in cityxy], [c[2] for c in cityxy]
        p["t"] = p.timestamp_ns / 1e9
        speed = {}
        for uid, g in p.groupby("track_uuid"):
            g = g.sort_values("t")
            t, X, Y = g.t.to_numpy(), g.cx.to_numpy(), g.cy_.to_numpy()
            for k in range(len(g)):
                lo = np.where(t >= t[k] - 0.5 - 1e-3)[0][0]
                hi = np.where(t <= t[k] + 0.5 + 1e-3)[0][-1]
                if t[k] - t[lo] < 0.2 - 1e-3 or t[hi] - t[k] < 0.2 - 1e-3:
                    continue
                speed[(uid, int(g.timestamp_ns.iloc[k]))] = math.hypot(X[hi] - X[lo], Y[hi] - Y[lo]) / (t[hi] - t[lo])
        rows_full, rows_win = [], []
        corners = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])
        for r in p.itertuples():
            fi = sidx[int(r.timestamp_ns)]
            cam_t = frames[fi]
            Rl, tl = pose_at(pts, pdf, r.timestamp_ns)
            Rc, tc = pose_at(pts, pdf, cam_t)
            Rb = quat_R(r.qw, r.qx, r.qy, r.qz)
            local = corners * np.array([r.length_m, r.width_m, r.height_m])
            ego_l = local @ Rb.T + np.array([r.tx_m, r.ty_m, r.tz_m])
            city = ego_l @ Rl.T + tl
            ego_c = (city - tc) @ Rc  # city -> ego at camera time
            cam = (ego_c - tsn) @ Rs
            if (cam[:, 2] <= 0.1).any():
                continue
            u = K.fx_px * cam[:, 0] / cam[:, 2] + K.cx_px
            v = K.fy_px * cam[:, 1] / cam[:, 2] + K.cy_px
            le, rr, tp, bt = max(u.min(), 0), min(u.max(), W), max(v.min(), 0), min(v.max(), H)
            if rr - le < 2 or bt - tp < 2:
                continue
            x, y, w, h = (le + rr) / 2 / W, (tp + bt) / 2 / H, (rr - le) / W, (bt - tp) / H
            sp = speed.get((r.track_uuid, int(r.timestamp_ns)), "")
            base = {"source_id": log, "frame-count": fi, "timestamp_micros": int(r.timestamp_ns // 1000),
                    "ground_truth_track_id": r.track_uuid, "instantaneous_total_speed_mps": sp,
                    "map_x": r.cx, "map_y": r.cy_, "distance_m": float(math.hypot(r.tx_m, r.ty_m)),
                    "cuboid_height_m": float(r.height_m), "crossing_track": 0}
            rows_full.append({**base, "x-center": x, "y-center": y, "width": w, "height": h})
            wb = to_window(x, y, w, h, W, H, top)
            if wb:
                rows_win.append({**base, "x-center": wb[0], "y-center": wb[1], "width": wb[2], "height": wb[3]})
        cols = ["source_id", "frame-count", "timestamp_micros", "ground_truth_track_id", "x-center", "y-center",
                "width", "height", "instantaneous_total_speed_mps", "map_x", "map_y", "distance_m", "cuboid_height_m",
                "crossing_track"]
        pd.DataFrame(rows_full, columns=cols).to_csv(out / "gt_full.csv", index=False)
        pd.DataFrame(rows_win, columns=cols).to_csv(out / "gt_window.csv", index=False)
        meta["gt_rows_full"], meta["gt_rows_window"] = len(rows_full), len(rows_win)
    json.dump(meta, open(out / "meta.json", "w"))
    done.write_text("ok")
    return log, "done"


# ----------------------------------------------------------------------------------------------------------- track
def track_log(args):
    rate, log = args
    out = SEQ / f"r{rate}" / log
    csvp = out / "crowd_yolo_botsort_bbox.csv"
    if (out / "TRACK_DONE").exists():
        return log, "skip"
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", "import cv2; cv2.setNumThreads(1); import torch; "
                        "torch.set_num_threads(2); torch.set_num_interop_threads(1); "
                        "from tools import speed_estimation_harness as h; "
                        f"h.mode_track_video({str(out / 'av2_front.mp4')!r}, "
                        f"{str(csvp)!r}, 'cpu', '-')"], env=env, capture_output=True, text=True)
    if r.returncode != 0 or not csvp.exists():
        (out / "track_error.txt").write_text(r.stdout[-3000:] + r.stderr[-3000:])
        return log, "fail"
    (out / "TRACK_DONE").write_text("ok")
    return log, "done"


def window_log(log, rate=10):
    out = SEQ / f"r{rate}" / log
    meta = json.load(open(SEQ / "r10" / log / "meta.json"))
    d = pd.read_csv(out / "crowd_yolo_botsort_bbox.csv")
    rows = []
    for r in d.itertuples(index=False):
        wb = to_window(r[1], r[2], r[3], r[4], meta["W"], meta["H"], meta["window_top"])
        if wb:
            rows.append([r[0], *wb, r[5], r[6], r[7]])
    pd.DataFrame(rows, columns=d.columns).to_csv(out / "crowd_yolo_botsort_bbox_window.csv", index=False)


# ----------------------------------------------------------------------------------------------------------- pick
def cadence_v1(t, w, h, fps):
    from utils.step_frequency.spectrum import step_frequency
    return step_frequency(t, w, h, fps)


def estimates(pred_path, fps, aspect, source_id, min_conf, metrics):
    rows = [r for r in metrics.load_bbox_csv(pred_path) if r.confidence >= min_conf]
    person = metrics.group_tracks([r for r in rows if r.class_id == 0])
    prof = metrics.build_scene_motion_profile(rows, float(fps))
    feats = metrics.contextual_track_features(person, float(fps), source_id, aspect, prof)
    out = {}
    for tid, f in feats.items():
        pr = metrics._predict_metric_speed(f, metrics._SPEED_MODEL)
        trk = sorted(person[tid], key=lambda r: r.frame)
        t = np.array([r.frame for r in trk], float) / fps
        w = np.array([r.width for r in trk])
        h = np.array([r.height for r in trk])
        cad, q = cadence_v1(t, w, h, fps) if len(t) >= 10 else (np.nan, 0.0)
        dur = float(t[-1] - t[0]) if len(t) else 0.0
        out[str(tid)] = {"estimate": pr.get("estimated_speed_mps"), "speed_status": pr.get("speed_status"),
                         "reject_reason": pr.get("reject_reason"),
                         "features": {k: getattr(f, k) for k in f.__dataclass_fields__}
                         if hasattr(f, "__dataclass_fields__") else {}, "median_box_h": float(np.median(h)),
                         "cad_hz": None if not np.isfinite(cad) else float(cad), "cad_q": float(q),
                         "cad_valid": int(q >= Q_V1 and dur >= MIN_S and float(np.median(h)) >= MIN_H),
                         "n_rows": len(trk), "first_frame": int(trk[0].frame), "last_frame": int(trk[-1].frame)}
    return out


def pick(geometry, iou_shift=0.0, rate=10):
    from utils.core import common
    from tools import speed_estimation_harness as harness
    from utils.crossing import metrics, waymo_calibration as wc
    from utils.crossing.detection import Detection
    metrics.load_tuned_pipeline_model(PIPE_MODEL)
    assert metrics._SPEED_MODEL, "frozen speed model not loaded"
    min_conf = float(common.get_configs("min_confidence"))
    base = dict(harness.CALIBRATION_MATCH_SETTINGS)
    harness.CALIBRATION_MATCH_SETTINGS["minimum_mean_iou"] = base["minimum_mean_iou"] - iou_shift
    suffix = "" if geometry == "full" else "_window"
    idx = SEQ / f"r{rate}" / f"index_{geometry}.csv"
    rows = []
    for log in sorted(os.listdir(SEQ / f"r{rate}")):
        d = SEQ / f"r{rate}" / log
        if not (d / "TRACK_DONE").exists() or not (SEQ / "r10" / log / f"gt_{geometry}.csv").exists():
            continue
        meta = json.load(open(SEQ / "r10" / log / "meta.json"))
        aspect = meta["W"] / (meta["H"] if geometry == "full" else WIN_H)
        rows.append({"source_id": log, "fps": rate, "aspect_ratio": aspect,
                     "prediction_bbox_csv": str(d / f"crowd_yolo_botsort_bbox{suffix}.csv"),
                     "ground_truth_bbox_csv": str(SEQ / "r10" / log / f"gt_{geometry}.csv")})
    pd.DataFrame(rows).to_csv(idx, index=False)
    seqs = wc._load_sequences(str(idx), harness, min_conf)
    det = Detection()
    params = {"boundary_left": 0.45, "boundary_right": 0.55, **det.crossing_parameter_defaults()}
    picks = wc._algorithm_detected_crossings(seqs, det, params)
    out = []
    for s in seqs:
        est = estimates(str(s.prediction_path), s.fps, s.aspect_ratio, s.source_id, min_conf, metrics)
        ego = pd.read_csv(SEQ / "r10" / s.source_id / "ego.csv").set_index("frame-count")
        gt = pd.read_csv(s.ground_truth_path)
        meta = json.load(open(SEQ / "r10" / s.source_id / "meta.json"))
        for pid in sorted(picks.get(s.source_id, set())):
            a = s.associations.get(pid)
            rec = {"log": s.source_id, "city": CITY.get(s.source_id, ""), "geometry": geometry, "iou_shift": iou_shift,
                   "prediction_track_id": pid, "associated": int(a is not None)}
            e = est.get(pid, {})
            rec.update({k: e.get(k) for k in ("estimate", "speed_status", "reject_reason", "median_box_h", "cad_hz",
                                              "cad_q", "cad_valid", "n_rows", "first_frame", "last_frame")})
            rec["features"] = json.dumps(e.get("features", {}), default=float)
            if a is not None:
                ref, n = wc._matched_waymo_speed_target(s, str(a["ground_truth_id"]), a)
                g = gt[gt.ground_truth_track_id == a["ground_truth_id"]]
                fr = [p for p, _ in a["matched_frame_pairs"]]
                rec.update({"ground_truth_track_id": a["ground_truth_id"], "reference_speed_mps": ref,
                            "reference_n": n, "matched_frames": a["match_frames"], "mean_iou": a["mean_iou"],
                            "cuboid_height_m": float(g.cuboid_height_m.median()),
                            "distance_m": float(g.distance_m.median()),
                            "ego_speed_mps": float(ego.loc[ego.index.intersection(fr), "ego_speed_mps"].median()),
                            "ego_yaw_rate_dps": float(ego.loc[ego.index.intersection(fr),
                                                              "ego_yaw_rate_dps"].median())})
            if geometry == "full" and e:
                # share of the track's frames whose box lies fully inside the 3:2 window
                d = pd.read_csv(s.prediction_path)
                d = d[d["unique-id"].astype(str) == pid]
                H, top = meta["H"], meta["window_top"]
                inside = ((d["y-center"] - d.height / 2) * H >= top) & ((d["y-center"] + d.height / 2) * H <= top +
                                                                        WIN_H)
                rec["window_inside_share"] = float(inside.mean()) if len(d) else None
            out.append(rec)
    harness.CALIBRATION_MATCH_SETTINGS.update(base)
    tag = f"{geometry}_iou{iou_shift:+.1f}_r{rate}"
    pd.DataFrame(out).to_csv(E / "results" / f"tracks_{tag}.csv", index=False)
    stats = {"sequences": len(seqs), "picks": sum(len(v) for v in picks.values()),
             "associated": int(sum(r["associated"] for r in out)), "match_settings": {**base,
                                                                                      "minimum_mean_iou": base[
                                                                                          "minimum_mean_iou"] -
                                                                                      iou_shift}}
    json.dump(stats, open(E / "results" / f"stats_{tag}.json", "w"), indent=1, default=float)
    log_(f"PICK {tag} {stats}")


CITY = {}


# ----------------------------------------------------------------------------------------------------------- r20
def r20_pairs():
    """10 Hz picked tracks -> 20 Hz track of the same pedestrian (box IoU on shared images) and its estimates."""
    from utils.core import common
    from utils.crossing import metrics
    metrics.load_tuned_pipeline_model(PIPE_MODEL)
    min_conf = float(common.get_configs("min_confidence"))
    out = []
    for geometry in ("window", "full"):
        T = pd.read_csv(E / "results" / f"tracks_{geometry}_iou+0.0_r10.csv")
        T = T[T.associated == 1]
        suffix = "" if geometry == "full" else "_window"
        for log, g in T.groupby("log"):
            d20 = SEQ / "r20" / log
            if not (d20 / "TRACK_DONE").exists():
                continue
            meta = json.load(open(SEQ / "r10" / log / "meta.json"))
            aspect = meta["W"] / (meta["H"] if geometry == "full" else WIN_H)
            f10 = pd.read_csv(SEQ / "r10" / log / "frames.csv").set_index("frame-count").image_ts_ns
            f20 = pd.read_csv(d20 / "frames.csv").set_index("image_ts_ns")["frame-count"]
            p10 = pd.read_csv(SEQ / "r10" / log / f"crowd_yolo_botsort_bbox{suffix}.csv")
            p20 = pd.read_csv(d20 / f"crowd_yolo_botsort_bbox{suffix}.csv")
            p20 = p20[(p20["yolo-id"] == 0) & (p20.confidence >= min_conf)]
            est20 = estimates(str(d20 / f"crowd_yolo_botsort_bbox{suffix}.csv"), 20, aspect, log, min_conf, metrics)
            for r in g.itertuples():
                a = p10[p10["unique-id"].astype(str) == str(r.prediction_track_id)]
                votes = {}
                for b in a.itertuples():
                    fr = f20.get(f10.get(b[8]))
                    if fr is None:
                        continue
                    for c in p20[p20["frame-count"] == fr].itertuples():
                        iou = box_iou((b[2], b[3], b[4], b[5]), (c[2], c[3], c[4], c[5]))
                        if iou >= 0.5:
                            votes[str(c[6])] = votes.get(str(c[6]), 0) + 1
                if not votes:
                    continue
                best = max(votes, key=votes.get)
                e = est20.get(best, {})
                out.append({"log": log, "geometry": geometry, "prediction_track_id": r.prediction_track_id,
                            "track20": best, "votes": votes[best], "rows10": len(a), "estimate10": r.estimate,
                            "status10": r.speed_status, "estimate20": e.get("estimate"),
                            "status20": e.get("speed_status"), "cad10": r.cad_hz, "cad_valid10": r.cad_valid,
                            "cad20": e.get("cad_hz"), "cad_valid20": e.get("cad_valid"),
                            "reference_speed_mps": r.reference_speed_mps})
    pd.DataFrame(out).to_csv(E / "results" / "rate20_pairs.csv", index=False)
    log_(f"R20 pairs {len(out)}")


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter > 0 else 0.0


# ----------------------------------------------------------------------------------------------------------- waymo
def waymo_positions():
    """Position-based reference (central difference over +-0.5 s of map_x/map_y at 10 Hz) against the label
    velocity."""
    out = []
    for split in ("training", "validation"):
        for sid in sorted(os.listdir(WAYMO / split)):
            f = WAYMO / split / sid / "waymo_ground_truth_bbox.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f, usecols=["frame-count", "timestamp_micros", "ground_truth_track_id", "map_x", "map_y",
                                        "instantaneous_total_speed_mps"]).drop_duplicates(["ground_truth_track_id",
                                                                                           "frame-count"])
            for gid, g in d.groupby("ground_truth_track_id"):
                g = g.sort_values("timestamp_micros")
                t = g.timestamp_micros.to_numpy() / 1e6
                X, Y, V = g.map_x.to_numpy(), g.map_y.to_numpy(), g.instantaneous_total_speed_mps.to_numpy()
                for k in range(len(g)):
                    lo = np.where(t >= t[k] - 0.5 - 1e-3)[0][0]
                    hi = np.where(t <= t[k] + 0.5 + 1e-3)[0][-1]
                    if t[k] - t[lo] < 0.2 - 1e-3 or t[hi] - t[k] < 0.2 - 1e-3:
                        continue
                    out.append((split, sid, gid, int(g["frame-count"].iloc[k]),
                                math.hypot(X[hi] - X[lo], Y[hi] - Y[lo]) / (t[hi] - t[lo]), V[k]))
    D = pd.DataFrame(out, columns=["split", "source_id", "gt_id", "frame", "pos_speed", "label_speed"])
    D.to_csv(E / "results" / "waymo_position_vs_label_frames.csv.gz", index=False)
    tr = D.groupby(["source_id", "gt_id"])[["pos_speed", "label_speed"]].median()
    res = {"frames": len(D), "tracks": len(tr),
           "frame_r": float(np.corrcoef(D.pos_speed, D.label_speed)[0, 1]),
           "frame_bias_mean": float((D.pos_speed - D.label_speed).mean()),
           "track_median_r": float(np.corrcoef(tr.pos_speed, tr.label_speed)[0, 1]),
           "track_median_bias_mean": float((tr.pos_speed - tr.label_speed).mean()),
           "track_median_bias_median": float((tr.pos_speed - tr.label_speed).median())}
    json.dump(res, open(E / "results" / "waymo_position_vs_label.json", "w"), indent=1)
    log_(f"WAYMO {res}")


# ----------------------------------------------------------------------------------------------------------- main
def main():
    stage = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    (E / "results").mkdir(parents=True, exist_ok=True)
    L = listing()
    CITY.update(dict(zip(L.log, L.city)))
    if stage == "prep":
        jobs = [(r.split, r.log, 10) for r in L.itertuples()]
        with ProcessPoolExecutor(workers) as ex:
            for i, (log, st) in enumerate(ex.map(prep_log, jobs)):
                if i % 25 == 0:
                    log_(f"prep {i}/{len(jobs)} {log} {st}")
    elif stage in ("track", "track20"):
        rate = 10 if stage == "track" else 20
        logs = sorted(os.listdir(SEQ / f"r{rate}"))
        jobs = [(rate, lg) for lg in logs if (SEQ / f"r{rate}" / lg / "PREP_DONE").exists()]
        fails = 0
        with ProcessPoolExecutor(workers) as ex:
            for i, (log, st) in enumerate(ex.map(track_log, jobs)):
                fails += st == "fail"
                if i % 10 == 0:
                    log_(f"{stage} {i}/{len(jobs)} {log} {st} fails={fails}")
        log_(f"{stage} done, fails={fails}")
    elif stage in ("window", "window20"):
        rate = 10 if stage == "window" else 20
        for lg in sorted(os.listdir(SEQ / f"r{rate}")):
            if (SEQ / f"r{rate}" / lg / "TRACK_DONE").exists():
                window_log(lg, rate)
    elif stage == "pick":
        for geometry in ("window", "full"):
            for shift in (0.0, 0.1):
                pick(geometry, shift)
    elif stage == "prep20":
        logs = set()
        for geometry in ("window", "full"):
            T = pd.read_csv(E / "results" / f"tracks_{geometry}_iou+0.0_r10.csv")
            logs |= set(T.loc[T.associated == 1, "log"])
        split = dict(zip(L.log, L.split))
        jobs = [(split[lg], lg, 20) for lg in sorted(logs)]
        log_(f"prep20 logs {len(jobs)}")
        with ProcessPoolExecutor(workers) as ex:
            list(ex.map(prep_log, jobs))
    elif stage == "r20":
        r20_pairs()
    elif stage == "waymo":
        waymo_positions()


if __name__ == "__main__":
    main()

"""Completeness of every stage of the Argoverse 2 chain (av2_chain.py).
Per log: listing -> prep (images, frames, video, reference boxes, ego) -> track -> window, at 10 Hz and 20 Hz.
Writes av2_completeness.json and av2_completeness_logs.csv."""
import sys
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RUN, remade  # noqa: E402

E = RUN / "argoverse2"
SEQ, IMG, META = E / "seq", E / "img", E / "meta"
L = pd.read_csv(E / "listing.csv")
use = L[L.ped_tracks_front_3s > 0]
rows = []
for rate in (10, 20):
    logs = sorted(use.log) if rate == 10 else sorted(os.listdir(SEQ / "r20"))
    for log in logs:
        d = SEQ / f"r{rate}" / log
        r = {"rate": rate, "log": log, "dir": d.exists(), "prep_done": (d / "PREP_DONE").exists(),
             "track_done": (d / "TRACK_DONE").exists(), "track_error": (d / "track_error.txt").exists()}
        if (d / "meta.json").exists():
            m = json.load(open(d / "meta.json"))
            r.update(meta_frames=m["frames"], gt_rows_full=m.get("gt_rows_full"),
                     gt_rows_window=m.get("gt_rows_window"))
        if (d / "frames.csv").exists():
            f = pd.read_csv(d / "frames.csv")
            r["frames_csv"] = len(f)
            r["frames_unique_images"] = f.image_ts_ns.nunique()
            r["images_missing"] = int(sum(not (IMG / log / f"{t}.jpg").exists() for t in f.image_ts_ns.unique()))
            if rate == 10:
                a = pd.read_feather(META / ("train" if (META / "train" / log).exists() else "val") / log /
                                    "annotations.feather", columns=["timestamp_ns"])
                sw = np.sort(a.timestamp_ns.unique())
                r["sweeps"] = len(sw)
                if len(sw) == len(f):
                    r["max_cam_lidar_gap_ms"] = float(np.abs(f.image_ts_ns.to_numpy() - sw).max() / 1e6)
        if (d / "av2_front.mp4").exists():
            c = cv2.VideoCapture(str(d / "av2_front.mp4"))
            r["video_frames"] = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
            r["video_fps"] = c.get(cv2.CAP_PROP_FPS)
            c.release()
        for name, key in (("crowd_yolo_botsort_bbox.csv", "bbox"), ("crowd_yolo_botsort_bbox_window.csv",
                                                                    "bbox_window")):
            if (d / name).exists():
                b = pd.read_csv(d / name)
                r[f"{key}_rows"] = len(b)
                r[f"{key}_person_tracks"] = int(b.loc[b["yolo-id"] == 0, "unique-id"].nunique())
                if key == "bbox":
                    r["bbox_max_frame"] = int(b["frame-count"].max()) if len(b) else -1
        if (d / "crowd_yolo_botsort_bbox.csv.audit.json").exists():
            a = json.load(open(d / "crowd_yolo_botsort_bbox.csv.audit.json"))
            r.update(audit_frames=a.get("frames_processed"), audit_model=a.get("model"),
                     audit_ultra=a.get("ultralytics_version"), audit_reid=a.get("tracker_settings",
                                                                                {}).get("with_reid"))
        if rate == 10:
            for g in ("full", "window"):
                p = d / f"gt_{g}.csv"
                if p.exists():
                    gt = pd.read_csv(p, usecols=["ground_truth_track_id", "instantaneous_total_speed_mps"])
                    r[f"gt_{g}_tracks"] = gt.ground_truth_track_id.nunique()
                    r[f"gt_{g}_speed_share"] = float(pd.to_numeric(gt.instantaneous_total_speed_mps,
                                                                   errors="coerce").notna().mean()) if len(
                                                                       gt) else None
        rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(remade("lidar/av2_completeness_logs.csv"), index=False)
S = {"listing_logs": len(L), "listing_split": L.split.value_counts().to_dict(), "logs_with_ped3s": len(use),
     "ped3s_tracks": int(use.ped_tracks_front_3s.sum())}
for rate, g in D.groupby("rate"):
    S[f"r{rate}"] = {"logs": len(g), "prep_done": int(g.prep_done.sum()), "track_done": int(g.track_done.sum()),
                     "track_error_files": int(g.track_error.sum()),
                     "frames_csv_eq_meta": int((g.frames_csv == g.meta_frames).sum()),
                     "video_frames_eq_frames": int((g.video_frames == g.frames_csv).sum()),
                     "video_frames_ne": g.loc[g.video_frames != g.frames_csv,
                                              ["log", "video_frames", "frames_csv"]].head(10).to_dict("records"),
                     "audit_frames_eq": int((g.audit_frames == g.frames_csv).sum()),
                     "audit_models": g.audit_model.value_counts().to_dict(),
                     "audit_ultra": g.audit_ultra.value_counts().to_dict(),
                     "images_missing_total": int(g.images_missing.fillna(0).sum()),
                     "frames_total": int(g.frames_csv.sum()), "bbox_files": int(g.bbox_rows.notna().sum()),
                     "bbox_window_files": int(g.bbox_window_rows.notna().sum()),
                     "logs_zero_person_tracks": int((g.bbox_person_tracks == 0).sum()),
                     "person_tracks_total": int(g.bbox_person_tracks.sum()),
                     "person_tracks_window_total": int(g.bbox_window_person_tracks.sum())}
    if rate == 10:
        S["r10"].update({"sweeps_eq_frames": int((g.sweeps == g.frames_csv).sum()),
                         "max_cam_lidar_gap_ms": {"median": float(g.max_cam_lidar_gap_ms.median()),
                                                  "max": float(g.max_cam_lidar_gap_ms.max())},
                         "dup_image_logs": int((g.frames_unique_images < g.frames_csv).sum()),
                         "gt_full_files": int(g.gt_full_tracks.notna().sum()),
                         "gt_window_files": int(g.gt_window_tracks.notna().sum()),
                         "gt_full_tracks": int(g.gt_full_tracks.sum()),
                         "gt_window_tracks": int(g.gt_window_tracks.sum()), "gt_full_rows": int(g.gt_rows_full.sum()),
                         "gt_window_rows": int(g.gt_rows_window.sum()),
                         "gt_speed_share_median": float(g.gt_full_speed_share.median())})
json.dump(S, open(remade("lidar/av2_completeness.json"), "w"), indent=1, default=str)
print(json.dumps(S, indent=1, default=str))
print("done")

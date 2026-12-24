"""People walking along the street (footpath walkers) against lidar speed, on the Waymo Open Dataset and Argoverse 2.

Every camera person track of at least 3 s is classified by the production box rule (Detection.pedestrian_crossing,
boundaries 0.45 / 0.55, default parameters, as in the speed validation); the road rule cannot be applied (no road
labels for these datasets). A track the rule does not count is a footpath walker. Camera tracks are matched to lidar
tracks by the strict association of the speed validation (waymo_calibration._load_sequences). Lidar speed: mean
per-frame planar speed of the matched lidar track over the camera track's span (first to last frame, shifted by the
association's frame offset), at least 5 frames with a speed. Step frequency: production code (step_frequency and
spectral_features on all person boxes of the track at 10 Hz, as for the stored lidar tables), validity v2
(utils.lidar.pedestrians.valid_step_frequency) and the rider share of the production tracks.
The crossers of the speed validation (193 Waymo, 30 Argoverse 2 tracks) are marked and computed by the same code.

Writes OUTPUT/lidar/footpath_detail.csv (with identifiers; not for the repository) and
OUTPUT/lidar/footpath_lidar.csv (dataset, arbitrary recording number, group and numbers; stored in
results/full_run/lidar/). Inputs: WAYMO_PRED (folder of the Waymo box files by split/recording), WAYMO_GT (the
ground-truth box files), AV2_SEQ (seq/r10 of av2_chain.py), INPUTS/lidar/waymo/waymo_diagnostics.pickle and the
Argoverse 2 track tables in INPUTS/lidar/av2/.
Usage: python footpath_walkers.py WAYMO_PRED WAYMO_GT AV2_SEQ [WORKERS]"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, OUTPUT  # noqa: E402
from utils.lidar.pedestrians import av2_population, valid_step_frequency  # noqa: E402
from utils.step_frequency.definitions import RIDER_SHARE  # noqa: E402
from utils.step_frequency.spectrum import MINIMUM_ROWS, spectral_features, step_frequency  # noqa: E402
from utils.step_frequency.tracks import BOX, _boxes_by_frame, _riding_share  # noqa: E402

RATE = 10.0
MINIMUM_SECONDS = 3.0
MINIMUM_LIDAR_FRAMES = 5
BICYCLE = 1


def _sequence(args):
    """Person tracks of one recording with their class (crosser by the box rule), lidar match and step frequency."""
    dataset, source, pred, gt, aspect = args
    from tools import speed_estimation_harness as harness
    from utils.core import common
    from utils.crossing import waymo_calibration as wc
    from utils.crossing.detection import Detection
    index = OUTPUT / "lidar" / "footpath_index" / f"{dataset}_{source}.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"source_id": source, "fps": RATE, "aspect_ratio": aspect, "prediction_bbox_csv": pred,
                   "ground_truth_bbox_csv": gt}]).to_csv(index, index=False)
    seqs = wc._load_sequences(str(index), harness, float(common.get_configs("min_confidence")))
    if not seqs:
        return []
    s = seqs[0]
    det = Detection()
    params = {"boundary_left": 0.45, "boundary_right": 0.55, **det.crossing_parameter_defaults()}
    picked = wc._algorithm_detected_crossings(seqs, det, params).get(source, set())
    d = pd.read_csv(pred)
    bicycles = _boxes_by_frame(d, [BICYCLE])
    people = d[d["yolo-id"] == 0].copy()
    people["uid"] = people["unique-id"].astype(str)
    out = []
    for uid, k in people.groupby("uid"):
        k = k.sort_values("frame-count").drop_duplicates("frame-count")
        frames = k["frame-count"].to_numpy(float)
        t = frames / RATE
        dur = float(t[-1] - t[0]) if len(t) else 0.0
        if dur < MINIMUM_SECONDS:
            continue
        w, h = k.width.to_numpy(float) * aspect, k.height.to_numpy(float)
        r = {"dataset": dataset, "source_id": source, "prediction_track_id": uid, "crosser": int(uid in picked),
             "n": len(t), "dur": dur, "med_h": float(np.median(h)),
             "rider_share": float(_riding_share(frames, k[BOX].to_numpy(float), bicycles))}
        if len(t) >= MINIMUM_ROWS:
            cad, q = step_frequency(t, w, h, RATE)
            features, _ = spectral_features(t, w, h, RATE)
            r.update(cad=cad, q=q, **{f: features[f] for f in ("p1", "p2", "octave", "peak_raw")})
        else:
            r.update(cad=np.nan, q=0.0, p1=np.nan, p2=np.nan, octave=0, peak_raw=np.nan)
        a = s.associations.get(uid)
        r["matched"] = int(a is not None)
        if a is not None:
            gid = str(a["ground_truth_id"])
            samples = s.ground_truth_speed_samples.get(gid, {})
            lo, hi = frames[0] + a["frame_offset"], frames[-1] + a["frame_offset"]
            v = np.array([x for f, x in samples.items() if lo <= f <= hi and np.isfinite(x) and x >= 0])
            r.update(ground_truth_track_id=gid, mean_iou=a["mean_iou"], match_frames=a["match_frames"],
                     gt_crossing=int(gid in s.crossing_tracks), lidar_n=len(v),
                     lidar_mean=float(v.mean()) if len(v) >= MINIMUM_LIDAR_FRAMES else np.nan)
        out.append(r)
    return out


def _jobs(waymo_pred, waymo_gt, av2_seq):
    jobs = []
    for split in ("training", "validation"):
        for source in sorted(os.listdir(waymo_gt / split)):
            gt = waymo_gt / split / source / "waymo_ground_truth_bbox.csv"
            pred = waymo_pred / split / source / "crowd_yolo_botsort_bbox.csv"
            if gt.is_file() and pred.is_file():
                jobs.append(("waymo", source, str(pred), str(gt), 1.5))
    import json
    for log in sorted(os.listdir(av2_seq)):
        d = av2_seq / log
        pred, gt = d / "crowd_yolo_botsort_bbox_window.csv", d / "gt_window.csv"
        if (d / "TRACK_DONE").exists() and pred.is_file() and gt.is_file():
            meta = json.load(open(d / "meta.json"))
            jobs.append(("av2", log, str(pred), str(gt), meta["W"] / 1033))
    return jobs


def _validation_sets():
    with open(INPUTS / "lidar/waymo/waymo_diagnostics.pickle", "rb") as file:
        roles = pickle.load(file)["roles"]
    used = ("training_cross_validation", "untouched_validation_test")
    recs = pd.concat([pd.DataFrame(roles[r]["records"]) for r in roles if r in used])
    recs = recs.dropna(subset=["waymo_reference_speed_mps", "algorithm_estimated_speed_mps"])
    waymo = set(zip(recs.source_id.astype(str), recs.prediction_track_id.astype(str)))
    ids = {"dtype": {"prediction_track_id": str}}
    av2 = av2_population(pd.read_csv(INPUTS / "lidar/av2/tracks_window_iou+0.0_r10.csv", **ids),
                         pd.read_csv(INPUTS / "lidar/av2/tracks_full_iou+0.0_r10.csv", **ids))
    return waymo | set(zip(av2.log.astype(str), av2.prediction_track_id.astype(str)))


def main():
    waymo_pred, waymo_gt, av2_seq = (Path(a).expanduser() for a in sys.argv[1:4])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    jobs = _jobs(waymo_pred, waymo_gt, av2_seq)
    print("recordings", len(jobs), flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, part in enumerate(pool.map(_sequence, jobs, chunksize=4)):
            rows.extend(part)
            if i % 100 == 0:
                print("done", i, flush=True)
    d = pd.DataFrame(rows)
    validation = _validation_sets()
    d["validation"] = [int((s, p) in validation) for s, p in zip(d.source_id, d.prediction_track_id)]
    d["valid_sf"] = (valid_step_frequency(d) & ~(d.rider_share >= RIDER_SHARE)).astype(int)
    d["group"] = np.where(d.validation == 1, "crosser_validation",
                          np.where(d.crosser == 1, "crosser_other", "footpath"))
    folder = OUTPUT / "lidar"
    d.to_csv(folder / "footpath_detail.csv", index=False)
    d["recording"] = d.groupby("dataset").source_id.transform(
        lambda x: pd.factorize(x.sample(frac=1, random_state=7))[0])
    keep = d[d.matched == 1]
    keep[["dataset", "recording", "group", "gt_crossing", "lidar_mean", "cad", "valid_sf", "dur"]].rename(
        columns={"lidar_mean": "lidar", "cad": "step_frequency"}).round(5).to_csv(
        folder / "footpath_lidar.csv", index=False)
    summary = d.groupby(["dataset", "group"]).agg(n=("dur", "size"), matched=("matched", "sum"),
                                                  valid=("valid_sf", "sum"))
    print(summary, flush=True)


if __name__ == "__main__":
    main()

"""Speed model without inputs relative to the segment's other pedestrians (the "absolute" model of the sensitivity).

Choice: among the qualified candidates of the Waymo calibration's cross-validation (fit_report.json) that have no input
named source_*, the one with the lowest cross-validated RMSE (ties: lower source-balanced MAE). Fit: the harness's own
fit path for that candidate (tools/speed_estimation_harness.py, mode_fit) on the development tracks of the calibration
manifest, features from the Waymo box files (no confidence filter). Check: its leave-one-video-out RMSE recomputed here
equals the stored one.

Reads INPUTS/lidar/waymo/fit_report.json, waymo_crossing_speed_manifest.csv and boxes/<split>/<source>/; writes
OUTPUT/speed_model/absolute_model.json, cv_predictions.csv (leave-one-video-out estimates of the development tracks)
and fit_check.json."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, OUTPUT, REPO  # noqa: E402
sys.path.insert(0, str(REPO / "tools"))
import speed_estimation_harness as H  # noqa: E402

W = INPUTS / "lidar/waymo"
OUT = OUTPUT / "speed_model"


def choose(candidates):
    """The qualified candidate without segment-relative inputs with the lowest cross-validated RMSE."""
    ok = [c for c in candidates if c["calibration_qualified"] and not any("source_" in f for f in c["feature_names"])]
    best = min(ok, key=lambda c: (c["rmse_mps"], c["source_balanced_mae_mps"]))
    print(len(ok), "qualified candidates without segment-relative inputs; chosen:", best["candidate"],
          best["feature_names"], "CV RMSE", best["rmse_mps"])
    assert best["candidate"] == "bounded_variance_calibration", "this script fits the bounded variance calibration"
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    best = choose(json.load(open(W / "fit_report.json"))["cross_validation"]["candidate_results"])
    spec = dict(primary=best["feature_names"][0], knots=best["spline_knot_count"], smoothing=best["spline_smoothing"],
                qridge=best["spline_quality_ridge"], blend=best["blend_weight"],
                factor=best["variance_expansion_factor"], cap=best["variance_correction_cap_mps"])
    rows = list(csv.DictReader(open(W / "waymo_crossing_speed_manifest.csv")))
    for r in rows:
        split = "training" if "/training/" in r["bbox_csv"] else "validation"
        r["bbox_csv"] = str(W / "boxes" / split / r["source_id"] / "crowd_yolo_botsort_bbox.csv")
    manifest = OUT / "manifest_local.csv"
    with open(manifest, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    R = H.load_manifest_feature_rows(str(manifest))
    dev = [r for r in R if r["split"] in {"train", "validation"} and H.base_rejection_reason(r["features"]) == ""]
    test = [r for r in R if r["split"] == "test" and H.base_rejection_reason(r["features"]) == ""]
    # leave-one-video-out, exactly as select_cross_validated_model does for this candidate
    pred = H.monotonic_spline_physics_blend_cross_validation_predictions(
        dev, "monotonic_spline_physics_blend", spec["primary"], [], spec["knots"], spec["smoothing"], spec["qridge"],
        spec["primary"], spec["blend"])
    bv = H.bounded_variance_cross_validation_predictions(pred, spec["factor"], spec["cap"])
    with open(OUT / "cv_predictions.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["source_id", "prediction_track_id", "cv_estimate", "reliable"])
        for r in bv:
            w.writerow([r["source_id"], r["prediction_track_id"], r["predicted_speed_mps"],
                        int(H.reliability_gate_reason_from_row(r) == "")])
    m = H.cross_validation_metrics([r for r in bv if H.reliability_gate_reason_from_row(r) == ""])
    # final fit on all development tracks (mode_fit, branch bounded_variance_calibration)
    comp = H.fit_monotonic_spline_components(dev, spec["primary"], [], spec["knots"], spec["smoothing"],
                                             spec["qridge"])
    comp.update(prediction_mode="monotonic_spline_physics_blend", blend_proxy_feature=spec["primary"],
                blend_weight=spec["blend"])
    base = {id(r): H.component_prediction(r["features"], comp) for r in dev}
    comp["variance_prediction_centre_mps"] = H.source_balanced_mean(dev, lambda r: base[id(r)])
    comp["variance_target_centre_mps"] = H.source_balanced_mean(dev, lambda r: r["ground_truth_speed_mps"])
    comp.update(variance_expansion_factor=spec["factor"], variance_correction_cap_mps=spec["cap"],
                prediction_mode="bounded_variance_calibration")
    text = json.dumps({"spec": spec, "components": comp}, indent=1,
                      default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o.item())
    (OUT / "absolute_model.json").write_text(text)
    frozen = json.loads(text)["components"]
    tp = np.array([H.component_prediction(r["features"], frozen) for r in test])
    tt = np.array([r["ground_truth_speed_mps"] for r in test])
    keys = ("tracks", "rmse_mps", "source_balanced_mae_mps", "pearson_correlation")
    out = {"development_tracks": len(dev), "test_tracks": len(test), "cv_recomputed": {k: m[k] for k in keys},
           "cv_stored": {k: best[k] for k in keys},
           "untouched_test": {"n": len(test), "rmse_mps": float(np.sqrt(np.mean((tp - tt) ** 2))),
                              "r": float(np.corrcoef(tp, tt)[0, 1])},
           "sha256": hashlib.sha256(text.encode()).hexdigest()}
    json.dump(out, open(OUT / "fit_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    assert abs(m["rmse_mps"] - best["rmse_mps"]) < 0.002, "the cross-validation does not reproduce the stored one"


if __name__ == "__main__":
    main()

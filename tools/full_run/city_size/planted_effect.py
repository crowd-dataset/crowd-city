"""Planted-effect check: does the analysis find a relation with city size that is known to be in the data?

Each segment of the localities of the main speed row is analysed at frame rate r * s with s = 1 + g * x, where r is
the video's exact rate and x the locality's log10 urban-centre population minus the mean over those localities: every
pedestrian of the locality then moves s times as fast in the footage, and nothing else changes. g = 0.197 plants the
classic relation (19.7 % of the mean per tenfold), g = 0.05 a weaker one, g = 0 is the control (must give the stored
speeds). The crossing speeds are recomputed with the repository's own report function (utils/crossing/metrics.py, as
in crossings/exact_rate_replay.py), then analysed as in the main analysis (crossings/reliable_crossings.py,
city_size/city_size_analysis.py), and the slope is converted to real units with the common-shift constant.

  planted_effect.py speeds LIMIT WORKERS LEVELS   R: recomputed speeds -> OUTPUT/planted/speeds_g<LEVELS>.csv.gz
                                                   (LIMIT 0 = all segments; e.g. LEVELS 0,0.05,0.197)
  planted_effect.py analyse SPEEDS...             recovery per level -> OUTPUT/remade/robustness/planted_effect.csv

Both steps need OUTPUT/remade/city_size/localities_P_speed.csv, written by city_size_analysis.py (the main row).
"""
import csv
import gzip
import json
import os
import subprocess
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path
for k in ("OMP_NUM_THREADS", "POLARS_MAX_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import HERE, INPUTS, OUTPUT, REPO, RUN, remade  # noqa: E402
os.chdir(REPO)
MAIN_ROWS = {"pooled": "R1 primary: GHSL, >= 50, OLS clustered",
             "within_country": "R5 within country (country fixed effects)"}


def population_offsets():
    """city_key -> x: log10 urban-centre population minus its mean over the localities of the main speed row."""
    import pandas as pd
    L = pd.read_csv(OUTPUT / "remade/city_size/localities_P_speed.csv", index_col=0).dropna(subset=["lpop_ghsl"])
    mp = pd.read_csv(INPUTS / "localities/mapping.csv")
    key = {r.id: f"{r.locality}_{r.lat}_{r.lon}" for r in mp.itertuples()}
    m = L.lpop_ghsl.mean()
    return {key[i]: float(p - m) for i, p in L.lpop_ghsl.items() if i in key}


def init():
    global M
    import polars as pl
    import utils.crossing.metrics as M
    orig = M.load_bbox_csv
    M.load_bbox_csv = lambda p: M.bbox_rows_from_polars(pl.read_parquet(p)) if str(p).endswith(".parquet") else orig(p)
    M.write_dict_csv = lambda path, rows, *a, **k: KEEP.__setitem__(os.path.basename(str(path)), rows)
    M.load_tuned_pipeline_model(INPUTS / "lidar/waymo/crowd_waymo_pipeline_model.json")
    assert M._SPEED_MODEL, "speed model not loaded"


KEEP = {}


def one(s):
    out = []
    for g in s["levels"]:
        fps = s["fps"] * (1 + g * s["x"])
        try:
            KEEP.clear()
            bad = []
            M.analyse_crowd_sources([{"source_id": s["stem"], "bbox_csv": s["path"], "fps": fps, "aspect_ratio": 16 /
                                      9, "locality": s["locality"], "state": s["state"], "country": s["country"],
                                      "crossing_track_ids": s["ids"]}], RUN / f"scratch/{os.getpid()}", True,
                                    bad.append)
            T = KEEP.get("crowd_crossing_speed_tracks.csv") or KEEP.get(
                "crowd_crossing_relative_motion_tracks.csv") or []
            for t in T:
                out.append([s["stem"], g, fps, t.get("prediction_track_id"), t.get("speed_status"),
                            t.get("estimated_crossing_speed_mps"), t.get("duration_seconds"),
                            t.get("speed_uncertainty_mps"), t.get("median_height")])
            if not T:
                out.append([s["stem"], g, fps, "", "NO_ROWS", (";".join(bad) + "|" + ",".join(KEEP))[:300], "", "",
                            ""])
        except Exception:
            out.append([s["stem"], g, fps, "", "ERROR", traceback.format_exc()[-300:], "", "", ""])
    return out


def speeds(limit, workers, levels):
    X = population_offsets()
    rate = {r["stem"]: float(r["video_fps"]) for r in csv.DictReader(gzip.open(INPUTS / "footage/frame_rates.csv.gz",
                                                                               "rt")) if r["video_fps"]}
    S = {}
    for r in csv.DictReader(gzip.open(INPUTS / "crossings/picks_name_rate.csv.gz", "rt")):
        st = r["segment"]
        if r["city_key"] not in X:
            continue
        S.setdefault(st, dict(stem=st, fps=rate.get(st, float(st.rsplit("_", 1)[1])), x=X[r["city_key"]],
                              levels=levels, path=f"{RUN}/detections/{st}.parquet", locality=r["locality"],
                              state=r["state"], country=r["country"], ids=[]))["ids"].append(r["track"])
    miss = {s for s in S if not os.path.exists(S[s]["path"])}
    print("segments", len(S), "picks", sum(len(s["ids"]) for s in S.values()), "no file", len(miss), "levels",
          levels, flush=True)
    todo = sorted((s for s in S.values() if s["stem"] not in miss), key=lambda s: s["stem"])[:limit or None]
    dst = OUTPUT / "planted" / ("speeds_g" + "_".join(str(v) for v in levels) + ".csv.gz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with gzip.open(f"{dst}.part", "wt", newline="") as h, get_context("spawn").Pool(workers, init) as p:
        w = csv.writer(h)
        w.writerow("segment g fps track status speed duration_s uncertainty median_height".split())
        for i, rows in enumerate(p.imap_unordered(one, todo), 1):
            w.writerows(rows)
            if i % 500 == 0 or i == len(todo):
                print(i, "of", len(todo), round(time.time() - t0), "s", flush=True)
    os.replace(f"{dst}.part", dst)


def level_inputs(d, g):
    """An inputs folder for level g: links to every input, with the planted speeds in crossings/picks.csv.gz."""
    import pandas as pd
    folder = OUTPUT / "planted" / f"g{g}"
    inputs, output = folder / "inputs", folder / "output"
    for f in INPUTS.rglob("*"):
        t = inputs / f.relative_to(INPUTS)
        if f.is_file() and not t.exists() and f.relative_to(INPUTS).as_posix() != "crossings/picks.csv.gz":
            t.parent.mkdir(parents=True, exist_ok=True)
            t.symlink_to(f)
    K = ["segment", "track"]
    base = pd.read_csv(INPUTS / "crossings/picks.csv.gz", dtype={"track": str, "video": str})
    P = base.merge(d[K + ["status", "speed"]], on=K, how="left")
    m = P.status.notna()
    P.loc[m, "valid"] = (P.status[m] == "valid").astype(int)
    P.loc[m, "speed_P"] = P.speed[m].where(P.status[m] == "valid")
    P[base.columns].to_csv(inputs / "crossings/picks.csv.gz", index=False)
    env = dict(os.environ, CROWD_FULL_RUN_INPUTS=str(inputs), CROWD_FULL_RUN_OUTPUT=str(output))
    for prog, args in (("crossings/reliable_crossings.py", []), ("city_size/city_size_analysis.py",
                                                                 ["--measure", "P_speed"])):
        if prog.startswith("city_size"):      # this level's reliable crossings replace the input
            t = inputs / "crossings/reliable_crossings.csv.gz"
            t.unlink(missing_ok=True)
            t.symlink_to(output / "remade/crossings/reliable_crossings.csv.gz")
        subprocess.run([sys.executable, str(HERE / prog), *args], env=env, check=True, stdout=subprocess.DEVNULL)
    return pd.read_csv(output / "remade/city_size/rows_P_speed.csv"), int(m.sum())


def analyse(files):
    import numpy as np
    import pandas as pd
    from utils.city_size.sources import Tables
    from utils.lidar.conversion import conversion_constants
    cs = conversion_constants(Tables(output=OUTPUT / "planted" / "tables", log=lambda *a: None))["common_shift"]
    kappa, mu, sigma = cs["value"], cs["lognormal_mu"], cs["lognormal_sigma"]
    rng = np.random.default_rng(20261218)
    nd = 200000
    kd = np.exp(rng.normal(mu, sigma, nd))
    d = pd.concat([pd.read_csv(f, dtype={"track": str}) for f in files])
    d["status"] = d.status.astype(str)
    res = []
    for g in sorted(d.g.unique()):
        T, n = level_inputs(d[d.g == g], g)
        for tag, name in MAIN_ROWS.items():
            r = T[T.row == name].iloc[0]
            mean = r.slope / (r.pct_of_mean_per_tenfold / 100)
            dr = rng.normal(r.slope, r.se, nd) / kd / mean * 100
            res.append(dict(planted_share_per_tenfold=g, row=tag, localities=int(r.n_localities),
                            crossings_recomputed=n, slope_as_estimated_pct=r.pct_of_mean_per_tenfold,
                            slope_real_pct=r.slope / kappa / mean * 100, slope_real_lo=float(np.quantile(dr, .025)),
                            slope_real_hi=float(np.quantile(dr, .975))))
    out = pd.DataFrame(res)
    unplanted = out[out.planted_share_per_tenfold == 0].set_index("row").slope_real_pct
    out["slope_real_minus_unplanted"] = out.slope_real_pct - out.row.map(unplanted)
    print("common-shift constant", json.dumps({k: cs[k] for k in ("value", "ci95")}))
    print(out.round(3).to_string(index=False))
    out.to_csv(remade("robustness/planted_effect.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    if sys.argv[1:2] == ["speeds"]:
        speeds(int(sys.argv[2]), int(sys.argv[3]), [float(v) for v in sys.argv[4].split(",")])
    elif sys.argv[1:2] == ["analyse"]:
        analyse(sys.argv[2:])
    else:
        sys.exit(__doc__)

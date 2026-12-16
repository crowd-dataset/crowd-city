"""Write the small tables the figures are drawn from (input of utils/plotting/paper_figures.py) from the results.

Run it after the three *_results.py scripts. It writes to output/paper_data/; the copy in the repository is
paper_data/.
Only the columns and keys the figures read are written; measure codes become plain names; recording ids are dropped.
The coast line comes from Natural Earth (public domain), as cartopy stores it; without that file the table of the
repository is copied."""
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import OUTPUT, REPO  # noqa: E402

B = OUTPUT
OUT = OUTPUT / "paper_data"
LAND = Path.home() / ".local/share/cartopy/shapefiles/natural_earth/physical/ne_110m_land.shp"
NAMES = {"P_speed": "speed", "sf_v2_crossers": "step_frequency_crossers", "sf_v2_footpath": "step_frequency_footpath"}
SPECS = ["pooled_ghsl", "pooled_map", "within_ghsl", "within_map", "gdp_ghsl", "gdp_map"]


def pick(d, keys):
    return {k: d[k] for k in keys}


def read(name):
    return pd.read_csv(B / "data" / name, float_precision="round_trip")


def write(df, name):
    df.to_csv(OUT / name, index=False)


def read_polygons(path):
    """Minimal ESRI shapefile reader for polygon records (type 5): list of (lon, lat) rings."""
    b = path.read_bytes()
    pos, rings = 100, []
    while pos < len(b):
        _, clen = struct.unpack(">ii", b[pos:pos + 8])
        rec = b[pos + 8:pos + 8 + 2 * clen]
        pos += 8 + 2 * clen
        if struct.unpack("<i", rec[:4])[0] != 5:
            continue
        npart, npts = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack(f"<{npart}i", rec[44:44 + 4 * npart])) + [npts]
        pts = np.frombuffer(rec[44 + 4 * npart:44 + 4 * npart + 16 * npts], dtype="<f8").reshape(-1, 2)
        rings += [pts[parts[i]:parts[i + 1]] for i in range(npart)]
    return rings


def results():
    R = json.load(open(B / "results_main.json"))
    R2 = json.load(open(B / "results_robustness.json"))
    cal, le = R["calibration"], R["lidar_elasticity"]
    out = {"conversion": {**pick(cal, ["average_derivative", "ci95", "n_tracks", "n_tracks_waymo", "n_tracks_av2"]),
                          "between_localities": cal["common_shift"]["value"], "r": R["pooled_model"]["r"],
                          "by_dataset": {k: cal["by_dataset"][k]["average_derivative"] for k in ("waymo", "av2",
                                                                                                 "pooled")}},
           "step_frequency": {"exponent_literature": R["literature"]["eps_lit"], "exponent_lidar": le["eps_reverse"],
                              "exponent_lidar_ci95": le["eps_reverse_ci"],
                              **pick(le, ["n", "n_waymo", "n_av2", "spearman"])},
           "classic_relation": {"ft_per_s_per_tenfold": R["literature"]["classic_fts_per_tenfold"],
                                "beta_at_mean": R["classic_beta_at_mean"]},
           "agreement": {k: pick(R["agreement"][k], ["r", "n"]) for k in ("crossers", "footpath")}, "measures": {}}
    for M, name in NAMES.items():
        m, classes = R[M], R2["classes"][M]
        for a, b in zip(m["classes"], classes, strict=True):  # the two analysis steps must describe the same classes
            assert {k: b[k] for k in a} == a, (M, a, b)
        unit = ["real_pct", "real_pct_lo", "real_pct_hi"] if M == "P_speed" else ["pct", "pct_lo", "pct_hi"]
        out["measures"][name] = {"classes": classes, "reliability": pick(m["reliability"],
                                                                         ["rms_se_of_means", "mean_tracks_per_video",
                                                                          "median_tracks_per_locality",
                                                                          "split_half_sb", "split_half_lo",
                                                                          "split_half_hi"]),
                                 "variance_shares": pick(m["extra"]["variance_shares"], ["track", "video", "locality",
                                                                                         "country"]),
                                 "variance_components": pick(m["extra"]["mixed"], ["var_track", "var_video",
                                                                                   "var_locality", "var_country"]),
                                 "controls": {k: dict(zip(("pct", "pct_lo", "pct_hi"), (c[u] for u in unit))) for k,
                                              c in m["controls"].items() if k != "companion_share" and c is not None}}
    return out


def main():
    OUT.mkdir(exist_ok=True)
    json.dump(results(), open(OUT / "results.json", "w"), indent=1, ensure_ascii=False)
    for M, name in NAMES.items():
        write(read(f"localities_{M}.csv")[["locality", "country", "iso3", "mean", "n", "lpop_ghsl"]],
              f"localities_{name}.csv")
    S = read("sample_localities.csv").rename(columns={f"{p}_{M}": f"{p}_{n}" for M, n in NAMES.items()
                                                      for p in ("tracks", "in50")})
    write(S[["locality", "country", "lat", "lon", "ucdb_pop", "population_locality", "lpop_ghsl"]
            + [f"{p}_{n}" for n in NAMES.values() for p in ("tracks", "in50")]], "sample_localities.csv")
    T = read("city_size_rows.csv")
    T = T[T.spec.isin(SPECS)].assign(measure=T.measure.map(NAMES))
    write(T[["measure", "spec"] + [f"share{a}{b}" for a in ("", "_lit", "_lidar") for b in ("", "_lo", "_hi")]],
          "city_size_slopes.csv")
    for ds in ("waymo", "av2"):
        write(read(f"{ds}_model.csv")[["lidar", "model"]], f"lidar_speed_{ds}.csv")
        write(read(f"{ds}_sf_v2.csv")[["ref", "cad"]].rename(columns={"ref": "lidar", "cad": "step_frequency"}),
              f"lidar_step_frequency_{ds}.csv")
    for k in ("crossers", "footpath"):
        write(read(f"agree_P_sf_v2_{k}.csv")[["p", "sf"]].rename(columns={"p": "speed", "sf": "step_frequency"}),
              f"agreement_{k}.csv")
    if LAND.exists():
        write(pd.concat([pd.DataFrame(r, columns=["lon", "lat"]).assign(ring=i)
                         for i, r in enumerate(read_polygons(LAND))])[["ring", "lon", "lat"]], "land_110m.csv")
    else:
        shutil.copy(REPO / "paper_data" / "land_110m.csv", OUT / "land_110m.csv")
    print("paper_data refreshed:", OUT)


if __name__ == "__main__":
    main()

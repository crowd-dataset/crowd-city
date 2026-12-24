"""The small tables the figures are drawn from (input of utils/plotting/city_size_figures.py), from the results.

Measure codes become plain names; only the columns and keys the figures read are written.
"""
import json
import shutil

import pandas as pd

NAMES = {"P_speed": "speed", "sf_v2_crossers": "step_frequency_crossers", "sf_v2_footpath": "step_frequency_footpath"}
SPECS = ["pooled_ghsl", "pooled_map", "within_ghsl", "within_map", "gdp_ghsl", "gdp_map"]


def pick(d, keys):
    return {k: d[k] for k in keys}


def figure_results(R, R2):
    """The numbers drawn or written in the figures."""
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
           "agreement": {k: pick(R["agreement"][k], ["r", "n"]) for k in ("crossers", "footpath")}, "measures": {},
           "published_studies": pick(R2["published_studies"],
                                     ["own_primary", "own_within", "classic_pct_at_own_mean"])}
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


def write_figure_data(src, R, R2, out, settlement_size=None):
    """Write the tables to the folder out and return it. R, R2: main and robustness results; settlement_size: the
    table of pace against settlement size (utils/city_size/small_settlements.py), if its stored tables exist."""
    out.mkdir(parents=True, exist_ok=True)
    if settlement_size is not None:
        settlement_size.to_csv(out / "settlement_size.csv", index=False, float_format="%.6g")

    def read(name):
        return pd.read_csv(src.output / "data" / name, float_precision="round_trip")

    def write(df, name):
        df.to_csv(out / name, index=False)

    with open(out / "results.json", "w", encoding="utf-8") as file:
        json.dump(figure_results(R, R2), file, indent=1, ensure_ascii=False)
    for M, name in NAMES.items():
        write(read(f"localities_{M}.csv")[["locality", "country", "iso3", "mean", "n", "lpop_ghsl"]],
              f"localities_{name}.csv")
    S = read("sample_localities.csv").rename(columns={f"{p}_{M}": f"{p}_{n}" for M, n in NAMES.items()
                                                      for p in ("tracks", "in50")})
    write(S[["locality", "country", "lat", "lon", "ucdb_pop", "population_locality", "lpop_ghsl"]
            + [f"{p}_{n}" for n in NAMES.values() for p in ("tracks", "in50")]], "sample_localities.csv")
    write(pd.DataFrame(R2["published_studies"]["rows"]), "published_studies.csv")
    write(pd.DataFrame(R2["specification_curve"]["rows"]).assign(measure=lambda d: d.measure.map(NAMES)),
          "specification_curve.csv")
    T = read("city_size_rows.csv")
    T = T[T.spec.isin(SPECS)].assign(measure=T.measure.map(NAMES))
    write(T[["measure", "spec"] + [f"share{a}{b}" for a in ("", "_lit", "_lidar") for b in ("", "_lo", "_hi")]],
          "city_size_slopes.csv")
    for ds in ("waymo", "av2"):
        for kind in ("speed", "step_frequency"):
            shutil.copyfile(src.path(f"lidar/{kind}_{ds}.csv"), out / f"lidar_{kind}_{ds}.csv")
    for k in ("crossers", "footpath"):
        write(read(f"agree_P_sf_v2_{k}.csv")[["p", "sf"]].rename(columns={"p": "speed", "sf": "step_frequency"}),
              f"agreement_{k}.csv")
    return out

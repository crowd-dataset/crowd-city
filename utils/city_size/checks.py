"""Checks of the calculated values against each other and against published ones."""
import pandas as pd

MAIN_ROWS = ["pooled_ghsl", "pooled_map", "within_ghsl", "within_map", "gdp_ghsl", "gdp_map"]


def consistency_checks(values, main, src, check):
    """Add the checks to check (a Checks object)."""
    def v(name):
        return float(values.get(name)["value"])

    # the largest upper limits that the text gives, again from the 18 main rows
    rows = pd.read_csv(src.output / "data" / "city_size_rows.csv")
    rows = rows[rows.spec.isin(MAIN_ROWS)]
    check("main rows", len(rows), 18, 0, "city_size_rows.csv")
    speed = rows.measure == "P_speed"
    for name, column in (("mainShareMaxCiUpper", "share_lit_hi"), ("mainShareMaxCiUpperLidar", "share_lidar_hi")):
        check(f"{name}: largest upper limit of the main rows", v(name),
              float((100 * rows.share_hi.where(speed, rows[column])).max()), 1e-6, "city_size_rows.csv")
    # the refit of the 15 places of the classic study gives the published equation
    published = main["literature"]
    for name, key, tolerance in (("classicRefitAllFts", "classic_fts_per_tenfold", 0.01),
                                 ("classicRefitAllIntercept", "classic_intercept_fts", 0.02),
                                 ("classicRefitAllR", "classic_r", 0.02), ("classicRefitAllRsq", "classic_r2", 0.005),
                                 ("classicRefitAllN", "classic_places", 0), ("classicWalkers", "classic_walkers", 0)):
        check(f"classic study, {key}: refit against the published value", v(name), published[key], tolerance,
              "Bornstein and Bornstein 1976")
    check("classic study: mean time in places above 200,000 (s)", v("classicCityMeanTime"), 9.8, 0.05,
          "Bornstein and Bornstein 1976")
    # Levine and Norenzayan 1999: which correlations exclude zero
    for name in ("SpeedRho", "SfCrossRho", "SfFootRho", "PopRho", "PopGhslRho"):
        low, high = v(f"fieldLev{name}Lo"), v(f"fieldLev{name}Hi")
        check(f"fieldLev{name}: the 95 % CI includes zero", int(low < 0 < high), 1, 0, "field/levine_*.json")
    check("fieldLevGdpRho: the 95 % CI is above zero", int(v("fieldLevGdpRhoLo") > 0), 1, 0, "field/levine_*.json")
    for name, expected, tolerance in (("fieldLevineN", 31, 0), ("fieldLevSpeedMean", 1.37, 0.005),
                                      ("fieldLevSpeedSD", 0.144, 0.0005)):
        check(f"{name}: as in the publication", v(name), expected, tolerance, "Levine and Norenzayan 1999")

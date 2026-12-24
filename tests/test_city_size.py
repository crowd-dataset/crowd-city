"""The last stage of analysis.py: tables, values and figures on walking pace and city size, from the stored results.

    uv run pytest tests/test_city_size.py
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from utils.city_size import report
from utils.city_size.values import text_table
from utils.plotting.city_size_figures import FIGURES
from utils.step_frequency import definitions
from utils.step_frequency.spectrum import step_frequency


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    folder, lines = tmp_path_factory.mktemp("city_size"), []
    report.run(output=folder / "output", figures=folder / "figures", log=lambda text: lines.append(str(text)))
    return folder, "\n".join(lines)


def test_stage_reports_every_value_table_and_figure(stage):
    pytest.importorskip("kaleido")
    folder, log = stage
    values = pd.read_csv(folder / "output/values.csv", keep_default_na=False)
    assert values.name.is_unique and len(values) > 3000
    for row in values.itertuples():         # the ends of an interval are printed with their estimate
        assert row.printed in log and (row.name in log or re.sub("(Lo|Hi|CI)$", "", row.name) in log), row.name
    assert "read from stored results: results/full_run/" in log
    assert values.topic.all() and all(f"\n{topic} (" in log for topic in values.topic.unique())
    for table in (folder / "output/tables").glob("*.csv"):
        cells = pd.read_csv(table, header=None, dtype=str, keep_default_na=False).to_numpy().ravel()
        assert not [cell for cell in cells if cell not in log], table.name
    for name in FIGURES:
        for kind in ("html", "png", "pdf"):
            assert (folder / "figures" / f"{name}.{kind}").stat().st_size > 10_000
        assert (folder / "figures" / f"{name}.html").stat().st_size > 3_000_000     # Plotly is embedded


def test_values_agree_with_each_other_and_with_the_stored_tables(stage):
    checks = pd.read_csv(stage[0] / "output/checks.csv")
    assert len(checks) > 300
    assert checks.ok.all(), checks[~checks.ok]


def test_step_frequency_of_a_simulated_walker():
    t = np.arange(0, 6, 1 / 30)
    h = np.full_like(t, 0.3)
    w = 0.1 * (1 + 0.25 * np.abs(np.sin(np.pi * 1.9 * t)))
    hz, quality = step_frequency(t, w, h, 30)
    assert hz == pytest.approx(1.9, rel=0.02)
    assert quality > definitions.DEFINITIONS["v2"]["quality"]


def test_text_table_aligns_the_columns():
    lines = text_table([["a", "b"], ["long cell", "1"]]).split("\n")
    assert lines[0].index("b") == lines[1].index("1")


def test_evidence_rows_and_footpath_lidar(stage):
    """Footpath walkers against lidar, hold-out and like-with-like rows: computed, counts as in the tables."""
    import json
    folder, log = stage
    res = json.loads((folder / "output" / "evidence_results.json").read_text())
    lidar = pd.read_csv("results/full_run/lidar/footpath_lidar.csv")
    valid = lidar[(lidar.group == "footpath") & (lidar.valid_sf == 1) & lidar.lidar.notna()]
    assert res["footpath_lidar"]["counts"]["footpath_valid"] == len(valid)
    h = res["holdout"]
    assert h["never_used"]["n"] == h["waymo_validation"]["n"] + h["argoverse2"]["n"]
    assert res["holdout"]["all"]["n"] == res["holdout"]["development"]["n"] + res["holdout"]["never_used"]["n"]
    for block in ("busy", "alone_day"):
        assert res["like_with_like"][block]
    assert "Footpath walkers against lidar" in log and "Like-with-like rows" in log


def test_evidence_helpers():
    from utils.city_size import evidence
    x, y, w = np.array([0., 1, 2]), np.array([1., 3, 5]), np.array([1., 2, 3])
    assert evidence._weighted_slope(x, y, w) == pytest.approx(2.0)
    d = pd.DataFrame({"dataset": ["a"] * 4 + ["b"] * 2, "recording": [0, 0, 1, 2, 0, 1]})
    for index, cluster in list(evidence._resampler(d, np.random.default_rng(0)))[:20]:
        assert (d.dataset.iloc[index] == "a").sum() in (3, 4, 5, 6) and len(np.unique(cluster)) == 5


def test_step_response_helpers():
    """Isotonic response of a power law equals its exponent; the clustered logit recovers a known slope."""
    from utils.city_size import evidence
    lv = np.log(np.linspace(0.5, 2.5, 400))
    assert evidence._isotonic_response(lv, 0.3 * lv) == pytest.approx(0.3 * (1 - 0.05), abs=0.03)
    rng = np.random.default_rng(1)
    x = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.5 + 1.0 * x)))).astype(float)
    b, se, groups = evidence._logit_cluster(y, x, np.arange(4000) // 4)
    assert abs(b - 1.0) < 4 * se and groups == 1000


def test_small_settlements_reproduce_the_protocol_runs(stage):
    """The stored tables of the small-settlement extension give the class differences of its two protocol runs:
    step frequency by size class from the box files, and crossing speed below 5,000 from the video windows."""
    folder, log = stage
    values = pd.read_csv(folder / "output/values.csv", keep_default_na=False).set_index("name")
    expected = {"UnderOneK": -3.38, "OneToFiveK": -3.17, "FiveToTwentyK": -1.93, "TwentyToFiftyK": -1.50,
                "FiftyToTwoHundredK": -0.79, "TwoHundredKToOneM": 0.62, "OverFiveM": 0.17}
    for tag, value in expected.items():
        assert abs(float(values.loc[f"smallStepClass{tag}", "value"]) - value) < 0.01, tag
    assert abs(float(values.loc["smallStepSlopeBelowFiftyK", "value"]) - 1.33) < 0.01
    assert abs(float(values.loc["smallWinSpeedUnderFiveK", "value"]) - (-2.78)) < 0.01
    assert abs(float(values.loc["smallWinSpeedUnderFiveKWithin", "value"]) - (-2.94)) < 0.01
    assert abs(float(values.loc["smallWinSpeedUnderFiveKDivK", "value"]) - (-7.78)) < 0.01
    assert values.loc["smallCrossVerdict", "printed"].startswith("(a)")
    assert values.loc["smallStepVerdict", "printed"].startswith("Smaller settlements are slower")
    assert values.loc["smallSmod", "printed"].startswith("not available")
    assert "Figure of pace against settlement size" in log


def test_classic_places_check():
    from utils.city_size.classic_places import classic_check
    lp = np.arange(2.0, 7.0, 0.5)
    places = [f"p{i}" for i in range(len(lp))]
    v = 1.0 + 0.5 * lp + np.array([0.02, -0.01, 0.0, 0.01, -0.02, 0.01, 0.0, -0.01, 0.02, -0.01])
    r = classic_check(places, 10 ** lp, v, 2.0, cut=10 ** 4.2, draws=500)
    assert r["slope"] == pytest.approx(1.0, abs=0.02) and r["lo"] < r["slope"] < r["hi"]
    assert r["boot_lo"] < r["slope"] < r["boot_hi"]
    assert len(r["leave_one_out"]) == 10 and r["large_n"] == 5 and r["small_n"] == 5
    assert r["drops_0"][0] is None and len(r["drops_0"][1]) == 7       # a tight line never reaches zero
    bp = pd.read_csv("results/full_run/field/bornstein_1976.csv")
    r = classic_check(bp.place, bp.population, bp.speed_m_per_min / 60 / 0.3048, 1.0, draws=200)
    assert r["slope_fts"] == pytest.approx(0.86, abs=0.01)          # the classic study gives 0.86 ft/s per tenfold


def test_settlement_shape_finds_a_known_breakpoint():
    from utils.city_size.settlement_shape import Shape, compare
    from utils.city_size.small_settlements import ols
    rng = np.random.default_rng(1)
    loc = pd.DataFrame({"locality_id": np.arange(400), "iso3": np.repeat([f"C{i}" for i in range(40)], 10),
                        "lS": rng.uniform(2.5, 7.0, 400)})
    d = loc.loc[loc.index.repeat(20)].reset_index(drop=True)
    effect = pd.Series(rng.normal(0, 0.05, 40), index=loc.iso3.unique())
    d["y"] = (0.02 * np.minimum(d.lS, 5.0) + d.iso3.map(effect) + rng.normal(0, 0.01, len(d)))
    d["S"] = 10 ** d.lS
    r = compare(d)
    assert r["broken"]["k"] == pytest.approx(5.0, abs=0.1) and r["best_cv"] == r["best_aic"] == "broken"
    assert r["broken"]["k_boot"][0] <= 5.0 <= r["broken"]["k_boot"][1]
    assert r["broken"]["above"][1] < 0 < r["broken"]["above"][2]          # flat above the breakpoint
    sh = Shape(d)                                                        # closed form = least squares with country FE
    b, V, G = ols(d.y, pd.DataFrame({"slope": d.lS}), d.iso3, fe=d.iso3)
    centred = d.groupby("iso3")[["y", "lS"]].transform("mean")
    resid = (d.y - centred.y) - b["slope"] * (d.lS - centred.lS)
    assert sh.profile("linear")[0] == pytest.approx(float((resid ** 2).sum()), rel=1e-9)


def test_traffic_covariate_absorbs_a_drop_it_causes():
    from utils.city_size.worldpop_traffic import village_drop_cov, with_size
    rng = np.random.default_rng(2)
    loc = pd.DataFrame({"locality_id": np.arange(300), "iso3": np.repeat([f"C{i}" for i in range(30)], 10)})
    loc["S"] = np.where(np.arange(300) % 3 == 0, 2e3, np.where(np.arange(300) % 3 == 1, 2e6, 1e5))
    d = loc.loc[loc.index.repeat(30)].reset_index(drop=True)
    d["log_vehicles"] = np.log1p(np.where(d.S < 5e3, 10, 40)) + rng.normal(0, 0.3, len(d))
    d["y"] = 0.05 * d.log_vehicles + rng.normal(0, 0.01, len(d))       # pace depends on traffic only
    without, with_ = village_drop_cov(d), village_drop_cov(d, ["log_vehicles"])
    assert without["within"][2] < 0 and with_["within"][1] < 0 < with_["within"][2]
    w = pd.DataFrame({"worldpop_5km": [0, 5e3]}, index=[0, 1])
    x = with_size(pd.DataFrame({"locality_id": [0, 1, 1], "y": [1.0, 2.0, 3.0]}), w, 5)
    assert len(x) == 2 and x.lS.iloc[0] == pytest.approx(np.log10(5e3))


def test_traffic_counts_vehicles_and_leaves_out_the_filming_car(tmp_path):
    from tools.full_run.small_settlements.traffic import count
    rows = []
    for f in range(1, 301):                     # 10 s at 30 frames per second
        rows.append([2, 0.5, 0.95, 0.6, 0.12, 1, 0.9, f])          # bonnet: bottom 1.01, wide, whole segment
        if f <= 60:
            rows.append([7, 0.3, 0.5, 0.1, 0.1, 2, 0.8, f])        # a truck for 2 s
        if f <= 10:
            rows.append([2, 0.6, 0.5, 0.1, 0.1, 3, 0.9, f])        # a car for 1/3 s: too short
        rows.append([0, 0.4, 0.5, 0.05, 0.2, 4, 0.9, f])           # a person
    cols = ["yolo-id", "x-center", "y-center", "width", "height", "unique-id", "confidence", "frame-count"]
    pd.DataFrame(rows, columns=cols).to_csv(tmp_path / "abc_0_30.csv", index=False)
    r = count(("abc_0_30", "new", 1, 10.0, [str(tmp_path)]))
    assert r["status"] == "ok" and r["trucks"] == 1 and r["cars"] == 0 and r["ego_tracks"] == 1
    assert r["vehicles_per_min"] == pytest.approx(6.0)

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

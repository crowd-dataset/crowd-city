"""Saving a figure must not open it in a web browser.

    uv run --with pytest python -m pytest tests/test_no_browser.py
"""

from __future__ import annotations

import ast
import webbrowser
from pathlib import Path

import plotly.graph_objects as go
import pytest

from utils.core import common
from utils.plotting.io import IO

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def opened(monkeypatch):
    """Addresses that the code tried to open in a browser."""
    calls = []
    for name in ("open", "open_new", "open_new_tab", "get"):
        monkeypatch.setattr(webbrowser, name, lambda *args, **kwargs: calls.append(args))
    return calls


def test_saving_a_figure_opens_no_browser(tmp_path, monkeypatch, opened):
    monkeypatch.setattr(common, "output_dir", str(tmp_path / "output"))
    monkeypatch.setattr(common, "root_dir", str(tmp_path))
    figure = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
    IO().save_plotly_figure(figure, "line", save_png=False, save_eps=False, save_final=True)
    assert (tmp_path / "output/line.html").stat().st_size > 1000
    assert (tmp_path / "figures/pipeline/line.html").stat().st_size > 1000
    assert opened == []


def test_every_plotly_file_is_written_without_opening_it():
    """plotly.offline.plot() opens the file unless auto_open=False is given."""
    for path in [ROOT / "analysis.py", *(ROOT / "utils").rglob("*.py"), *(ROOT / "tools").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                options = {k.arg: getattr(k.value, "value", None) for k in node.keywords}
                called = ast.unparse(node.func)
                if called.endswith("offline.plot") or called in ("plot", "pyo.plot") or "auto_open" in options:
                    assert options.get("auto_open") is False, f"{path.relative_to(ROOT)}:{node.lineno}"

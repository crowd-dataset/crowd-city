"""The figures of the paper are written from paper_data/ alone.

    uv run pytest tests/test_paper_figures.py
"""

from __future__ import annotations

import pytest

pytest.importorskip("kaleido")

from utils.plotting.paper_figures import FIGURES, write_paper_figures  # noqa: E402


def test_write_paper_figures(tmp_path):
    paths = write_paper_figures(out_dir=tmp_path)
    assert len(FIGURES) == 6
    assert sorted(p.name for p in tmp_path.glob("*.html")) == sorted(f"{name}.html" for name in FIGURES)
    assert sorted(paths) == sorted(tmp_path.iterdir())
    for path in paths:
        assert path.stat().st_size > 10_000, path
    for html in tmp_path.glob("*.html"):        # Plotly is embedded, not loaded from a CDN
        assert html.stat().st_size > 3_000_000, html

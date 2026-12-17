"""Where the tables of the city-size analysis come from, and the record of it in the log.

Two sources: the tables that this run of analysis.py made from its own detections (the run folder) and the stored
results of the full run (results/full_run/, part of the repository). The run folder is used only when the run covers
every locality of the stored results, because slopes across localities need all of them; otherwise the stored tables
are
used. Every block of the analysis logs which files it read and from which of the two sources.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STORED = ROOT / "results" / "full_run"
OUTPUT = ROOT / "_output" / "city_size"


class Tables:
    """Paths of the input tables by name, e.g. "crossings/picks.csv.gz"."""

    def __init__(self, stored: Path = STORED, run: Optional[Path] = None, output: Path = OUTPUT,
                 log: Callable[[str], None] = print) -> None:
        self.stored = Path(stored)
        self.run = Path(run) if run else None
        self.output = Path(output)
        self.log = log
        self.used: dict[str, str] = {}
        self._block: Optional[dict[str, str]] = None
        (self.output / "data").mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        """The table of this run if it made one, else the stored one."""
        for folder, origin in ((self.run, "run"), (self.stored, "stored")):
            if folder is not None and (folder / name).exists():
                self.used[name] = origin
                if self._block is not None:
                    self._block[name] = origin
                return folder / name
        raise FileNotFoundError(f"{name} is neither in this run's tables nor in {self.stored}")

    def exists(self, name: str) -> bool:
        return any(folder is not None and (folder / name).exists() for folder in (self.run, self.stored))

    def label(self, name: str) -> str:
        """The table's file as text, relative to the repository."""
        path = self.path(name)
        for folder, text in ((self.run, "this run: "), (self.stored, "results/full_run/")):
            if folder is not None and path.is_relative_to(folder):
                return text + name
        return str(path)

    def csv(self, name: str, **options) -> pd.DataFrame:
        return pd.read_csv(self.path(name), **options)

    def json(self, name: str) -> dict:
        with open(self.path(name)) as file:
            return json.load(file)

    @contextlib.contextmanager
    def block(self, title: str):
        """Log, after a part of the analysis, where its inputs came from."""
        outer, self._block = self._block, {}
        try:
            yield
        finally:
            read, self._block = self._block, outer
            for origin, text in (("run", "from this run"), ("stored", "read from stored results")):
                names = sorted(name for name, where in read.items() if where == origin)
                if names:
                    folder = "" if origin == "run" else "results/full_run/"
                    self.log(f"{title}: {text}: " + ", ".join(folder + name for name in names) + ".")


def plain(value):
    """JSON form of numpy values."""
    return value.item() if hasattr(value, "item") else str(value)


def save_json(value, path: Path) -> dict:
    """Write value and return it as it reads back (numpy values and tuples become plain ones)."""
    text = json.dumps(value, indent=1, default=plain)
    Path(path).write_text(text)
    return json.loads(text)


class Checks:
    """Comparisons of a number with the same number from another table; a difference is reported, not hidden."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def __call__(self, name, value, expected, tolerance, source) -> None:
        self.rows.append({"quantity": name, "value": value, "expected": expected,
                          "difference": abs(value - expected), "tolerance": tolerance,
                          "ok": bool(abs(value - expected) <= tolerance), "source": source})

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["quantity", "value", "expected", "difference", "tolerance", "ok",
                                                "source"])

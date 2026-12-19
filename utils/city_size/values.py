"""The values and tables that the analysis reports: collected in one place, written to _output/city_size/ and logged.

A value has a key, the number, the number as it is printed, its unit, a description, and its source: calculated here
(which step), read from a stored result, recorded by hand review, or a setting of the code.
"""
import re

import pandas as pd


def number(v, nd, sign=False):
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def signed(v, nd=2, sign=True):
    """Table cell, with a minus sign in maths mode; a value that rounds to zero is printed without a sign."""
    s = number(v, nd, sign)
    return number(0.0, nd) if float(s) == 0 else s.replace("-", "$-$")


def interval(v, lo, hi, nd=2, sign=True):
    return f"{signed(v, nd, sign)} [{signed(lo, nd, sign)}, {signed(hi, nd, sign)}]"


def count(v):
    return f"{int(v):,}"


class Values:
    """Values and tables in the order in which they are added; topic: the heading under which the log lists the values
    that follow."""

    def __init__(self):
        self.topic = "Data and selection of footage"
        self.rows = []
        self.tables = {}

    def add(self, name, value, nd=2, unit="", desc="", source="", sign=False, text=None):
        """One value; nd: decimals printed (0: whole number with thousands separators); text: printed instead."""
        assert name.isalpha(), name
        if text is None:
            text = count(round(value)).replace(",", "{,}") if nd == 0 else number(value, nd, sign)
        self.rows.append({"name": name, "topic": self.topic, "value": value, "formatted": text, "unit": unit,
                          "description": desc, "source": source})

    def add_interval(self, name, v, lo, hi, nd=2, unit="", desc="", source="", sign=True):
        """A value and its 95 % confidence interval: the value, the two limits, and all three together (CI)."""
        self.add(name, v, nd, unit, desc, source, sign)
        self.add(name + "Lo", lo, nd, unit, desc + " (95 % CI lower)", source, sign)
        self.add(name + "Hi", hi, nd, unit, desc + " (95 % CI upper)", source, sign)
        self.add(name + "CI", v, nd, unit, desc + " with 95 % CI", source,
                 text=f"{number(v, nd, sign)} [{number(lo, nd, sign)}, {number(hi, nd, sign)}]")

    def recorder(self, default):
        """add() and add_interval() with a default source."""
        def add(name, value, nd=2, unit="", desc="", source=default, sign=False, text=None):
            self.add(name, value, nd, unit, desc, source, sign, text)

        def add_interval(name, v, lo, hi, nd=2, unit="", desc="", source=default, sign=True):
            self.add_interval(name, v, lo, hi, nd, unit, desc, source, sign)

        return add, add_interval

    def get(self, name):
        return next(row for row in self.rows if row["name"] == name)

    def table(self, name, lines, note=None):
        self.tables[name] = (list(lines), note)

    def frame(self):
        frame = pd.DataFrame(self.rows)
        assert frame.name.is_unique, frame[frame.name.duplicated()].name.tolist()
        return frame


def plain_text(cell):
    """Text of a table cell without its LaTeX commands."""
    cell = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", "", cell)
    cell = cell.replace(r"\%", "%").replace("$-$", "-").replace(r"\geq", ">=").replace("$<$", "<").replace(r"\pm", "±")
    for symbol in ("beta", "varepsilon", "rho"):
        cell = cell.replace("\\" + symbol, {"varepsilon": "elasticity"}.get(symbol, symbol))
    cell = re.sub(r"\$?\^\{([a-z])\}\$?", r" (\1)", cell)
    cell = re.sub(r"_\{(\d+)\}", r"\1", cell)
    cell = re.sub(r"\\textit", "", cell)
    cell = re.sub(r"\\[a-zA-Z]+(\[[^\]]*\])?", "", cell)
    return re.sub(r"\s+", " ", re.sub(r"[{}$~]", "", cell)).strip()


def table_rows(lines):
    """Rows of cells of a LaTeX tabular; a cell over several columns is followed by empty ones."""
    rows = []
    for line in "\n".join(lines).split(r"\\"):
        line = re.sub(r"(?m)^%.*$", "", line)
        line = re.sub(r"\\(top|mid|bottom)rule|\\addlinespace(\[[^\]]*\])?|\\cmidrule(\([a-z]+\))?\{[^}]*\}"
                      r"|\\begin\{tabular\}\{.*\}|\\end\{tabular\}", "", line).strip()
        if not line:
            continue
        row = []
        for cell in re.split(r"(?<!\\)&", line):
            span = re.search(r"\\multicolumn\{(\d+)\}", cell)
            row += [plain_text(cell)] + [""] * (int(span[1]) - 1 if span else 0)
        rows.append(row)
    width = max(map(len, rows))
    return [row + [""] * (width - len(row)) for row in rows]


def text_table(rows):
    """The rows as aligned lines of text. A cell over several columns may run on into the empty cells after it."""
    last = len(rows[0]) - 1
    widths = [max([len(row[i]) for row in rows if i == last or row[i + 1] or not row[i]] or [1]) for i in
              range(last + 1)]
    lines = []
    for row in rows:
        line, end = "", 0
        for cell, width in zip(row, widths):
            line = line.ljust(end) + cell if cell else line
            end += width + 2
            if len(line) >= end:          # a long cell: keep a gap before the next one
                line += "  "
        lines.append(line.rstrip())
    return "\n".join(lines)

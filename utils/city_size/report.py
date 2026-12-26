"""Last stage of analysis.py: walking pace and city size.

run() calculates every table and value of the analysis, draws the figures, and logs all of them, by topic and with the
source of every input (this run, or the stored results of the full run). Files:
_output/city_size/values.csv, tables/ (CSV, text and LaTeX), checks.csv, data/, and the figures in figures/city_size/.
"""
import csv
import time
from pathlib import Path

from utils.city_size import values as v
from utils.city_size.absolute_model import CONVERSION, TABLE, absolute_model_results, add_absolute_model_values
from utils.city_size.checks import consistency_checks
from utils.city_size.evidence import evidence_results
from utils.city_size.expansion import available as expansion_available, expansion_results
from utils.city_size.figure_data import write_figure_data
from utils.city_size.small_settlements import small_settlement_results
from utils.city_size.frame_rate_results import frame_rate_results
from utils.city_size.main_results import main_results
from utils.city_size.measures import Measures
from utils.city_size.robustness import robustness_results
from utils.city_size.sources import OUTPUT, ROOT, STORED, Checks, Tables
from utils.city_size.values_evidence import add_evidence_values
from utils.city_size.values_expansion import add_expansion_values
from utils.city_size.values_small_settlements import add_small_settlement_values
from utils.city_size.values_frame_rates import add_frame_rate_values
from utils.city_size.values_planted import add_planted_effect_values
from utils.city_size.values_main import add_main_values
from utils.city_size.values_methods import add_method_values
from utils.city_size.values_robustness import add_robustness_values
from utils.lidar import pedestrians
from utils.lidar.conversion import conversion_constants

FIGURES = ROOT / "figures" / "city_size"
TITLES = {"city_size": "City size and walking pace",
          "city_size_calibration": "City size and crossing speed under alternative conversion constants",
          "sample_by_region": "Sample by world region and income group",
          "robustness": "Robustness of the relation between pace and city size",
          "lidar_comparison": "Validation against lidar",
          "step_frequency_definitions": "Definitions of step frequency",
          "controls": "Positive controls", "income": "National income and pace",
          "field_studies": "Comparison with hand-timed walking speeds",
          "classic_places": "The places of the classic study",
          "step_frequency_confirmed": "Step frequency of confirmed road crossings",
          "equivalence": "Equivalence of the main rows with no relation",
          "temperature": "Temperature as a positive control", "bayes_factor": "Bayes factors for no relation",
          "published_studies": "Published studies of walking speed and city size",
          "absolute_model": "Crossing speed from a speed model without segment-relative inputs"}


def run(run_tables=None, stored=STORED, output=OUTPUT, figures=FIGURES, log=print):
    """Calculate, draw and log everything. run_tables: folder with this run's tables, if it covers all localities."""
    start = time.time()
    src = Tables(stored=stored, run=run_tables, output=output, log=log)
    log("Walking pace and city size: tables, values and figures.")
    checks, values = Checks(), v.Values()
    with src.block("Conversion of speed differences to real units"):
        constants = conversion_constants(src)
    with src.block("Comparison with lidar"):
        lidar = pedestrians.load(src, constants, checks)
    with src.block("Localities, crossings and step frequency"):
        data = Measures(src, constants)
        main = main_results(src, data, constants, lidar, checks)
    with src.block("Robustness, controls, income and field studies"):
        robust = robustness_results(src, data, constants, main, lidar, checks)
        if src.exists(TABLE) and src.exists(CONVERSION):
            robust["absolute_model"] = absolute_model_results(src, data, main, checks)
    with src.block("Frame rates, confirmed crossings and companions"):
        rates = frame_rate_results(src, data, constants, main, robust, lidar, checks)
    with src.block("Footpath walkers against lidar, hold-out and like-with-like rows"):
        evidence = evidence_results(src, data, constants, main, lidar, checks)
    small = None
    if src.exists("small_settlements/segments.csv.gz"):
        with src.block("Walking pace in small settlements"):
            small = small_settlement_results(src, checks)
    expansion = None
    if small is not None and expansion_available(src):
        with src.block("Walking pace with more localities and footage"):
            expansion = expansion_results(src, small, checks, log)
    with src.block("Tables and values"):
        add_main_values(src, values, main)
        add_robustness_values(src, values, main, robust)
        add_method_values(src, values, main, robust, constants)
        add_frame_rate_values(src, values, main, robust, rates)
        add_planted_effect_values(src, values)
        add_evidence_values(src, values, evidence)
        if "absolute_model" in robust:
            add_absolute_model_values(values, robust["absolute_model"])
        if small is not None:
            add_small_settlement_values(values, small, log)
        if expansion is not None:
            add_expansion_values(values, expansion, log, src.output)
    consistency_checks(values, main, src, checks)

    frame = values.frame()
    frame["printed"] = [str(text).replace("{,}", ",") for text in frame.formatted]
    frame[["topic", "name", "description", "printed", "unit", "value", "source", "formatted"]].to_csv(
        src.output / "values.csv", index=False)
    _write_tables(src, values, log)
    _log_values(frame, log)
    _log_checks(src, checks, log)
    written = _figures(src, main, robust, figures, log, small)
    log(f"Walking pace and city size: {len(frame)} values, {len(values.tables)} tables and {len(written)} figure "
        f"files in {time.time() - start:.0f} s. Values: {_short(src.output / 'values.csv')}; tables: "
        f"{_short(src.output / 'tables')}; figures: {_short(figures)}.")
    return frame, values


def _short(path):
    path = Path(path)
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


def _write_tables(src, values, log):
    folder = src.output / "tables"
    folder.mkdir(exist_ok=True)
    for name, (lines, note) in values.tables.items():
        rows = v.table_rows(lines)
        (folder / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with open(folder / f"{name}.csv", "w", newline="", encoding="utf-8") as file:
            csv.writer(file, lineterminator="\n").writerows(rows)
        text = f"{TITLES[name]}\n{v.text_table(rows)}"
        if note:
            (folder / f"{name}_note.txt").write_text(note.strip() + "\n", encoding="utf-8")
            text += f"\nNotes: {note.strip()}"
        (folder / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
        log(text)


def _log_values(frame, log):
    """The values under their topics, one line each; a value with its confidence interval is one line (NAME stands for
    NAME, NAMELo, NAMEHi, NAMECI)."""
    names = set(frame.name)
    groups = {n for n in names if {n + "Lo", n + "Hi", n + "CI"} <= names}
    skip = {n + suffix for n in groups for suffix in ("Lo", "Hi", "CI")}
    printed = dict(zip(frame.name, frame.printed))
    shown = frame[~frame.name.isin(skip)]
    for topic, rows in shown.groupby("topic", sort=False):
        log(f"{topic} ({len(rows)} values):")
        for row in rows.itertuples():
            text = printed[row.name + "CI"] if row.name in groups else row.printed
            unit = f" {row.unit}" if row.unit else ""
            log(f"{row.description}: {text}{unit} ({row.name}; {row.source})")


def _log_checks(src, checks, log):
    table = checks.table()
    table.to_csv(src.output / "checks.csv", index=False)
    for row in table[~table.ok].itertuples():
        log(f"CHECK FAILED: {row.quantity}: {row.value}, expected {row.expected} ({row.source}).")
    log(f"Checks of the values against each other and against the stored tables: {int(table.ok.sum())} of "
        f"{len(table)} agree.")


def _figures(src, main, robust, folder, log, small=None):
    data = write_figure_data(src, main, robust, Path(folder) / "source_data",
                             None if small is None else small["figure"])
    try:
        from utils.plotting.city_size_figures import write_figures
        written = write_figures(data, folder)
    except Exception as error:         # e.g. no image export on this machine; the tables and values stand
        log(f"The figures could not be written: {error}")
        return []
    log(f"Data behind the figures: {_short(data)}")
    for path in written:
        log(f"Figure written: {_short(path)}")
    return written

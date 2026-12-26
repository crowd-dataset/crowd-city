"""One chunk of the expansion run: stage2_run.py (analysis.py with the final pass's configuration, video windows read
over SFTP) unchanged, except that the process ends after the crossing-speed report, so the city figures and the
other outputs of analysis.py are not drawn (they are not needed and took most of the second stage's time).

Usage: python expand_run.py CONFIG_BASE MAPPING CITIES_JSON VIDEO_LISTING WORKDIR   (same as stage2_run.py)"""
import os
import runpy
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
import utils.crossing.metrics as metrics  # noqa: E402

_report = metrics.run_integrated_speed_report
WORK = Path(sys.argv[5])   # stage2_run.py replaces sys.argv before analysis.py runs


def _report_then_stop(*args, **kwargs):
    summary = _report(*args, **kwargs)
    crowd = (summary or {}).get("crowd", {})
    print(f"{time.strftime('%F %T')} expansion chunk: crossing-speed report written "
          f"(cities {crowd.get('cities_analysed', 0)}, crossings {crowd.get('detected_crossing_tracks', 0)}); "
          "figures off, run ends here.", flush=True)
    (WORK / "SPEED_REPORT_DONE").write_text(time.strftime("%F %T\n"))
    raise SystemExit(0)


metrics.run_integrated_speed_report = _report_then_stop
here = Path(__file__).resolve().parent
runpy.run_path(str(here / "stage2_run.py"), run_name="__main__")

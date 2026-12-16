"""Calculate every number and table of the paper from the input files.

    python paper_analysis/run_all.py [--from SCRIPT]

Runs the scripts of build/ in order and stops at the first that fails. The input files are read from CROWD_PAPER_INPUTS
(default paper_analysis/inputs/), everything is written to CROWD_PAPER_OUTPUT (default paper_analysis/output/).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = ["calibration", "main_results", "numbers_main", "robustness_results", "rate_results", "numbers_robustness",
         "numbers_methods", "numbers_rates", "figure_data", "check_numbers"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="first", choices=STEPS, default=STEPS[0], help="start at this script")
    first = ap.parse_args().first
    build = Path(__file__).resolve().parent / "build"
    for step in STEPS[STEPS.index(first):]:
        t = time.time()
        print(f"== {step}", flush=True)
        r = subprocess.run([sys.executable, str(build / f"{step}.py")])
        if r.returncode:
            sys.exit(f"{step}.py failed")
        print(f"== {step} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()

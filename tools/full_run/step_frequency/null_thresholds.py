"""q thresholds at 1 % and 0.1 % false positives from the same synthetic null as the first definition's Q
(first_definition.synth null=True, fps 10/30 x dur 3/5/8 s, 1.8 Hz carrier, 6 cells), with
 2,000 draws per cell (12,000)
instead of 150 so that the 0.1 % quantile rests on 12 draws. Also the 5 % quantile from these draws."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import remade  # noqa: E402
import first_definition as cb  # noqa: E402
cb.rng = np.random.default_rng(2026)
nulls = np.array([cb.cadence(*cb.synth(1.8, fps, dur, null=True), fps)[1] for fps in (10, 30) for dur in (3, 5, 8)
                  for _ in range(2000)])
out = {"draws": int(len(nulls)), "q95": float(np.quantile(nulls, .95)), "q99": float(np.quantile(nulls, .99)),
       "q999": float(np.quantile(nulls, .999)), "v1_Q": 9.809912655253058}
json.dump(out, open(remade("step_frequency/null_thresholds.json"), "w"), indent=1)
print(out)

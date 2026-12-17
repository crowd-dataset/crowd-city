"""Population of the urban centre of every locality: downloads the GHS Urban Centre Database (GHS-UCDB R2024A V1-2,
277 MB) to RUN/ghsl and matches the localities of the mapping. The rule is in utils/reference/urban_centres.py.
Writes localities/ghsl_match.csv."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, RUN, remade  # noqa: E402
from utils.reference.urban_centres import download, match  # noqa: E402

out = match(pd.read_csv(INPUTS / "localities/mapping.csv"), download(RUN / "ghsl"))
out.to_csv(remade("localities/ghsl_match.csv"), index=False)
print("localities", len(out), out.match.value_counts().to_dict(),
      "in several centres", int((out.n_containing > 1).sum()))

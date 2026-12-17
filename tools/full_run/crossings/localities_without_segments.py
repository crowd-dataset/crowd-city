"""Which of the 1,000 listed localities have no analysable segment. Runs the repository's own selection code with the
repository's config (mapping, n_cities, detection files)."""
import json
import sys
from pathlib import Path
import polars as pl
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import remade  # noqa: E402
import analysis  # noqa: E402
from utils.core import common  # noqa: E402
from utils.core.metadata import MetaData  # noqa: E402
limit = analysis._normalise_city_limit(common.get_configs("n_cities"))
df_all = analysis._select_cities_by_footage(pl.read_csv(common.get_configs("mapping")), limit)
lookup = MetaData.segment_lookup(df_all)
have = {int(v[0]) for v in lookup.values()}
rows = [dict(id=int(i), locality=loc, state=s, iso3=c) for i, loc, s,
        c in df_all.select(["id", "locality", "state", "iso3"]).iter_rows() if int(i) not in have]
json.dump({"indexed": df_all.height, "with_segments": len(have), "without": rows},
          open(remade("footage/localities_without_segments.json"), "w"), indent=1)
print("done", df_all.height, len(have), len(rows))

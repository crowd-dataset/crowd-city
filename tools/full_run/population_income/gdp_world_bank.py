"""World Bank GDP per capita (national), from api.worldbank.org (NY.GDP.PCAP.CD current US$,
NY.GDP.PCAP.PP.KD PPP constant 2021 int$; 2005-2024). Per locality of the mapping:
value in the median upload year of its videos (years after 2024 -> 2024; a missing year -> nearest available year)."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import INPUTS, remade  # noqa: E402
rows = []
for ind in ("NY.GDP.PCAP.CD", "NY.GDP.PCAP.PP.KD"):
    for r in json.load(open(INPUTS / f"economy/{ind}.json"))[1]:
        rows.append((ind, r["countryiso3code"], int(r["date"]), r["value"]))
wb = pd.DataFrame(rows, columns=["indicator", "iso3", "year", "value"]).dropna()
wb.to_csv(remade("economy/world_bank_gdp_per_head_2005_2024.csv"), index=False)
mp = pd.read_csv(INPUTS / "localities/mapping.csv")


def med_year(s):
    ys = [int(x[-4:]) for x in str(s).strip("[]").split(",") if x.strip()[-4:].isdigit()]
    return int(np.median(ys)) if ys else np.nan


mp["upload_year"] = mp.upload_date.map(med_year)
out = mp[["id", "locality", "country", "iso3", "upload_year"]].copy()
for ind, col in (("NY.GDP.PCAP.CD", "gdp_pc_usd"), ("NY.GDP.PCAP.PP.KD", "gdp_pc_ppp2021")):
    w = wb[wb.indicator == ind]
    by = {k: g.set_index("year").value for k, g in w.groupby("iso3")}
    vals = []
    for iso, y in zip(out.iso3, out.upload_year):
        s = by.get(iso)
        if s is None or s.empty:
            vals.append(np.nan)
            continue
        y = 2024 if not np.isfinite(y) else min(int(y), 2024)
        vals.append(float(s.iloc[np.argmin(np.abs(s.index.values - y))]))
    out[col] = vals
out.to_csv(remade("localities/gdp_per_head_world_bank.csv"), index=False)
print(len(out), "localities; missing usd", out.gdp_pc_usd.isna().sum(), "ppp", out.gdp_pc_ppp2021.isna().sum())
print(out[out.gdp_pc_ppp2021.isna()].iso3.value_counts().head(20).to_dict())
print(out.upload_year.describe())

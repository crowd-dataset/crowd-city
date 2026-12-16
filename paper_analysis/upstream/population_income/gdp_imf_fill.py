"""IMF WEO fill for Taiwan and Venezuela. Source: api.imf.org SDMX 2.1,
dataflow IMF.RES,WEO (9.0.0), PPPPC (GDP per capita, PPP, current international $) and NGDPRPC (GDP per capita,
constant prices, national currency), 2005-2024.
Recipe to the World Bank unit (PPP, constant 2021 international $): value(y) = PPPPC(2021) * NGDPRPC(y) /
NGDPRPC(2021).
Acceptance: same recipe on every country in both sources, median |% diff| from WB NY.GDP.PCAP.PP.KD
under 5 % -> fill TWN and VEN in gdp_per_head_world_bank.csv's PPP column (marked gdp_ppp_source); Cuba stays out."""
import sys
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import INPUTS, remade  # noqa: E402
s = (INPUTS / "economy/imf_weo_ppppc_ngdprpc_2005_2024.xml").read_text()
rows = []
for m in re.finditer(r'<Series ([^>]*?)(?:/>|>(.*?)</Series>)', s, re.S):
    a = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
    for y, v in re.findall(r'TIME_PERIOD="(\d{4})" OBS_VALUE="([^"]+)"', m.group(2) or ""):
        rows.append((a["COUNTRY"], a["INDICATOR"], int(y), float(v)))
imf = pd.DataFrame(rows, columns=["iso3", "ind", "year", "v"]).pivot_table(index=["iso3", "year"], columns="ind",
                                                                           values="v").reset_index()
base = imf[imf.year == 2021].set_index("iso3")
imf["ppp2021"] = imf.apply(lambda r: base.PPPPC.get(r.iso3, np.nan) * r.NGDPRPC / base.NGDPRPC.get(r.iso3, np.nan),
                           axis=1)
wb = pd.read_csv(INPUTS / "economy/world_bank_gdp_per_head_2005_2024.csv")
wb = wb[wb.indicator == "NY.GDP.PCAP.PP.KD"][["iso3", "year", "value"]]
j = imf.merge(wb, on=["iso3", "year"]).dropna(subset=["ppp2021", "value"])
j["absdiff_pct"] = (j.ppp2021 / j.value - 1).abs() * 100
by_c = j.groupby("iso3").absdiff_pct.median()
out = {"countries_in_both": int(j.iso3.nunique()), "country_years": int(len(j)),
       "median_abs_pct": float(j.absdiff_pct.median()), "p95_abs_pct": float(j.absdiff_pct.quantile(0.95)),
       "median_abs_pct_2021": float(j[j.year == 2021].absdiff_pct.median()),
       "median_abs_pct_country_medians": float(by_c.median()), "p95_country_medians": float(by_c.quantile(0.95))}
fill = imf[imf.iso3.isin(["TWN", "VEN"])][["iso3", "year", "ppp2021"]].dropna()
out["filled_series"] = {c: {int(y): round(v, 1) for y, v in zip(g.year, g.ppp2021)} for c, g in fill.groupby("iso3")}
out["accepted"] = out["median_abs_pct"] < 5
L = pd.read_csv(INPUTS / "localities/gdp_per_head_world_bank.csv")
L["gdp_ppp_source"] = np.where(L.gdp_pc_ppp2021.notna(), "World Bank NY.GDP.PCAP.PP.KD", "")
if out["accepted"]:
    f = {(c, y): v for c, y, v in fill.itertuples(index=False)}
    for i, r in L[L.iso3.isin(["TWN", "VEN"]) & L.gdp_pc_ppp2021.isna()].iterrows():
        y = min(max(int(r.upload_year), 2005), 2024)
        ys = [yy for (c, yy) in f if c == r.iso3]
        if not ys:
            continue
        yy = min(ys, key=lambda t: abs(t - y))
        L.loc[i, "gdp_pc_ppp2021"] = f[(r.iso3, yy)]
        L.loc[i, "gdp_ppp_source"] = f"IMF WEO PPPPC 2021 x NGDPRPC growth ({yy})"
out["filled_localities"] = int((L.gdp_ppp_source.str.startswith("IMF")).sum())
out["ppp_missing_after"] = int(L.gdp_pc_ppp2021.isna().sum())
out["ppp_missing_after_by_iso3"] = L[L.gdp_pc_ppp2021.isna()].iso3.value_counts().head(12).to_dict()
L.to_csv(remade("localities/gdp_per_head.csv"), index=False)
json.dump(out, open(remade("economy/imf_fill.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "filled_series"}, indent=1))

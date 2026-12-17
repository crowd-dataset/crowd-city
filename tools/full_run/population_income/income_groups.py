"""World Bank country classification by income, FY2025, from CLASS.xlsx
(https://datacatalogfiles.worldbank.org/ddh-published/0037712/DR0090755/CLASS.xlsx) to csv, one file per sheet:
the sheet "List of economies" is the input economy/world_bank_income_groups.csv. Minimal xlsx reader (zip + XML).
Usage: python income_groups.py <folder with CLASS.xlsx>"""
import csv
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

D = sys.argv[1]
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
z = zipfile.ZipFile(f"{D}/CLASS.xlsx")
ss = []
if "xl/sharedStrings.xml" in z.namelist():
    for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
        ss.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
wb = ET.fromstring(z.read("xl/workbook.xml"))
rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
rmap = {r.get("Id"): r.get("Target") for r in rels}
for sh in wb.find("m:sheets", NS):
    name = sh.get("name")
    tgt = rmap[sh.get(f"{{{NS['r']}}}id")].lstrip("/")
    tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt
    rows = []
    for row in ET.fromstring(z.read(tgt)).iter(f"{{{NS['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", NS):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            idx = 0
            for ch in col:
                idx = idx * 26 + ord(ch) - 64
            v = c.find("m:v", NS)
            if c.get("t") == "s" and v is not None:
                val = ss[int(v.text)]
            elif c.get("t") == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(f"{{{NS['m']}}}t"))
            else:
                val = v.text if v is not None else ""
            cells[idx - 1] = val
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    with open(f"{D}/CLASS_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(name, len(rows))

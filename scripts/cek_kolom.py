import csv, sys
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
KUNCI = ["Country", "ConvertedCompYearly", "CompTotal", "RemoteWork", "WorkSetting", "JobSat",
         "AISelect", "AISent", "AIAcc", "AIThreat", "WorkExp", "YearsCodePro", "YearsCode",
         "DevType", "OrgSize", "Age", "Employment", "Industry", "ICorPM", "EdLevel", "Education",
         "MainBranch", "CodeMain", "LanguageHaveWorkedWith"]
csv.field_size_limit(10**9)
headers = {}
for y in range(2021, 2027):
    with open(RAW / str(y) / "results.csv", encoding="utf-8-sig", newline="") as f:
        headers[y] = next(csv.reader(f))
print("kolom".ljust(24), *[str(y) for y in headers])
for k in KUNCI:
    print(k.ljust(24), *[("ya  " if k in h else " -  ") for h in headers.values()])
print()
for y, h in headers.items():
    print(y, len(h), "kolom")
# kolom mirip untuk tahun yang berganti nama
for y, h in headers.items():
    cand = [c for c in h if any(s in c.lower() for s in ("remote", "setting", "sat", "comp", "ai", "exp", "role", "branch"))]
    print(y, cand[:40])

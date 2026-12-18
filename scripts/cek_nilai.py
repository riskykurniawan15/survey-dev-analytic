from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
COLS = ["ResponseId", "ConvertedCompYearly", "RemoteWork", "WorkSetting", "JobSat", "AISelect", "Country", "WorkExp"]
for y in range(2021, 2027):
    hdr = pd.read_csv(RAW / str(y) / "results.csv", nrows=0, encoding="utf-8-sig").columns
    df = pd.read_csv(RAW / str(y) / "results.csv", usecols=[c for c in COLS if c in hdr], encoding="utf-8-sig", low_memory=False)
    print(f"\n===== {y}: {len(df):,} baris")
    if "ConvertedCompYearly" in df:
        print("  gaji terisi:", f"{df.ConvertedCompYearly.notna().sum():,}", " median:", df.ConvertedCompYearly.median())
    for c in ("RemoteWork", "WorkSetting", "AISelect"):
        if c in df:
            print(f"  {c}:", df[c].value_counts(dropna=False).head(7).to_dict())
    if "JobSat" in df:
        print("  JobSat:", df.JobSat.notna().sum(), "terisi; nilai:", sorted(df.JobSat.dropna().unique().tolist())[:15])
    if y == 2025:
        lokal = pd.read_csv(BASE / "so_dev_survey.csv", usecols=["ResponseId", "ConvertedCompYearly", "JobSat"], low_memory=False)
        m = lokal.merge(df[["ResponseId", "ConvertedCompYearly", "JobSat"]], on="ResponseId", suffixes=("_lokal", "_2025"))
        sama = ((m.ConvertedCompYearly_lokal == m.ConvertedCompYearly_2025) | (m.ConvertedCompYearly_lokal.isna() & m.ConvertedCompYearly_2025.isna())).mean()
        print(f"  CUPLIKAN LOKAL: {len(lokal)} baris, {len(m)} ResponseId cocok dengan 2025, gaji identik {sama:.1%}")

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
OUT = BASE / "data" / "olah" / "responden_2021_2026.csv.gz"

TAHUN = range(2021, 2027)
GAJI_MIN = 1_000  # aturan Tugas 1: gaji tahunan < USD 1.000 dianggap tidak wajar

MODE = {
    "Fully remote": "Remote",
    "Remote": "Remote",
    "Hybrid (some remote, some in-person)": "Hybrid",
    "Hybrid (some remote, leans heavy to in-person)": "Hybrid",
    "Hybrid (some in-person, leans heavy to flexibility)": "Hybrid",
    "Your choice (very flexible, you can come in when you want or just as needed)": "Hybrid",
    "Full in-person": "Kantor",
    "In-person": "Kantor",
}


# Kategori ukuran organisasi berubah antartahun ("2 to 9" dan "10 to 19" menjadi "Less than 20"),
# sehingga diseragamkan ke empat kelompok. Freelancer tunggal dan "tidak tahu" dibiarkan kosong.
UKURAN_ORG = {
    "2 to 9 employees": "Kecil (< 100)",
    "10 to 19 employees": "Kecil (< 100)",
    "Less than 20 employees": "Kecil (< 100)",
    "20 to 99 employees": "Kecil (< 100)",
    "100 to 499 employees": "Menengah (100–999)",
    "500 to 999 employees": "Menengah (100–999)",
    "1,000 to 4,999 employees": "Besar (1.000–9.999)",
    "5,000 to 9,999 employees": "Besar (1.000–9.999)",
    "10,000 or more employees": "Sangat besar (≥ 10.000)",
}


def baca(tahun: int) -> pd.DataFrame:
    f = RAW / str(tahun) / "results.csv"
    hdr = set(pd.read_csv(f, nrows=0, encoding="utf-8-sig").columns)
    ingin = [
        "ResponseId", "MainBranch", "CodeMain", "Employment", "RemoteWork", "WorkSetting",
        "ConvertedCompYearly", "JobSat", "AISelect", "Country", "WorkExp", "YearsCodePro",
        "OrgSize", "Age", "Industry", "DevType", "Role", "ICorPM",
    ]
    return pd.read_csv(f, usecols=[c for c in ingin if c in hdr], encoding="utf-8-sig", low_memory=False)


def profesional(df: pd.DataFrame) -> pd.Series:
    if "CodeMain" in df:  # 2026
        return df["CodeMain"].eq("I create code as a primary part of my job")
    return df["MainBranch"].eq("I am a developer by profession")


def karyawan(df: pd.DataFrame) -> pd.Series:
    e = df["Employment"].fillna("")
    return e.str.contains("Employed") & ~e.str.contains("Not employed")


def pakai_ai(s: pd.Series, tahun: int) -> pd.Series:
    """1 = memakai alat AI, 0 = tidak, NaN = tidak menjawab. Bentuk pertanyaan berubah tiap tahun."""
    if tahun < 2023:
        return pd.Series(np.nan, index=s.index)
    out = pd.Series(np.nan, index=s.index)
    jawab = s.notna()
    if tahun <= 2025:
        out[jawab] = s[jawab].str.startswith("Yes").astype(float)
    else:  # 2026: pilihan ganda jenis alat; "I don't use AI tools" berarti tidak memakai
        tidak = s[jawab].str.contains("use AI tools", regex=False) & s[jawab].str.startswith("I don")
        out[jawab] = (~tidak).astype(float)
    return out


def harmonisasi() -> pd.DataFrame:
    bagian = []
    for t in TAHUN:
        df = baca(t)
        n_awal = len(df)
        df = df[profesional(df) & karyawan(df)].copy()
        mode_asli = df["WorkSetting"] if "WorkSetting" in df else df.get("RemoteWork")
        out = pd.DataFrame({
            "Tahun": t,
            "ResponseId": df["ResponseId"],
            "Mode": mode_asli.map(MODE) if mode_asli is not None else np.nan,
            "Gaji": df["ConvertedCompYearly"].where(df["ConvertedCompYearly"] >= GAJI_MIN),
            "JobSat": df["JobSat"] if "JobSat" in df else np.nan,
            "PakaiAI": pakai_ai(df["AISelect"], t) if "AISelect" in df else np.nan,
            "Negara": df["Country"],
            "Pengalaman": pd.to_numeric(df["WorkExp"] if "WorkExp" in df else df.get("YearsCodePro"), errors="coerce"),
            "UkuranOrg": df["OrgSize"].map(UKURAN_ORG),
            "Usia": df.get("Age"),
            "Industri": df.get("Industry"),
            "Peran": df["DevType"] if "DevType" in df else df.get("Role"),
            "ICorPM": df.get("ICorPM"),
        })
        print(f"{t}: {n_awal:,} responden -> {len(out):,} pengembang profesional berstatus karyawan")
        bagian.append(out)
    return pd.concat(bagian, ignore_index=True)


if __name__ == "__main__":
    data = harmonisasi()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT, index=False, compression="gzip")
    print(f"Tersimpan: {OUT.relative_to(BASE)} ({len(data):,} baris)")

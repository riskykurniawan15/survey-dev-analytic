from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "olah" / "responden_2021_2026.csv.gz"
MODES = ["Kantor", "Hybrid", "Remote"]
OPSI = {"Kantor": "A · Kantor penuh", "Hybrid": "B · Hybrid", "Remote": "C · Remote-first"}
N_MIN = 30


@dataclass(frozen=True)
class DefKPI:
    kode: str
    nama: str
    satuan: str
    target_teks: str
    rumus: str
    desimal: int = 1


KPI = {
    "K1": DefKPI("K1", "Tingkat puas", "%", "≥ 70%", "JobSat ≥ 7 / yang menjawab JobSat × 100%"),
    "K2": DefKPI("K2", "Tingkat kurang puas", "%", "≤ 10%", "JobSat ≤ 4 / yang menjawab JobSat × 100%"),
    "K3": DefKPI("K3", "Indeks gaji pasar", "", "95–110",
                 "Median gaji mode ÷ median semua mode di negara yang sama × 100 (berbobot n; negara n ≥ 30 per mode)"),
    "K4": DefKPI("K4", "Pangsa talenta", "%", "≥ 30%", "Responden dengan mode ini / yang menjawab mode kerja × 100%"),
}

STATUS_LABEL = {
    "hijau": ("✔", "Memenuhi"),
    "kuning": ("▲", "Perlu perhatian"),
    "merah": ("✖", "Kritis"),
    "abu": ("○", "Data tidak cukup"),
}


def muat(path: Path = DATA) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def saring(df: pd.DataFrame, negara: str | None = None, ukuran: str | None = None) -> pd.DataFrame:
    if negara:
        df = df[df["Negara"] == negara]
    if ukuran:
        df = df[df["UkuranOrg"] == ukuran]
    return df


def status(kode: str, nilai: float | None, n: int) -> str:
    """Aturan status subbab 7.6.5 sesuai lembar spesifikasi; abu bila data tidak cukup."""
    if nilai is None or (isinstance(nilai, float) and np.isnan(nilai)) or n < N_MIN:
        return "abu"
    if kode == "K1":
        return "hijau" if nilai >= 70 else "kuning" if nilai >= 65 else "merah"
    if kode == "K2":
        return "hijau" if nilai <= 10 else "kuning" if nilai <= 13 else "merah"
    if kode == "K3":
        if 95 <= nilai <= 110:
            return "hijau"
        if 85 <= nilai < 95 or 110 < nilai <= 120:
            return "kuning"
        return "merah"
    if kode == "K4":
        return "hijau" if nilai >= 30 else "kuning" if nilai >= 20 else "merah"
    raise ValueError(kode)


def selisih_target(kode: str, nilai: float) -> float | None:
    """Selisih terhadap batas target terdekat (positif = melewati target ke arah baik untuk K1/K4)."""
    if nilai is None or np.isnan(nilai):
        return None
    if kode == "K1":
        return nilai - 70
    if kode == "K2":
        return nilai - 10
    if kode == "K4":
        return nilai - 30
    if kode == "K3":
        if nilai < 95:
            return nilai - 95
        if nilai > 110:
            return nilai - 110
        return 0.0
    raise ValueError(kode)


def _indeks_gaji(x: pd.DataFrame) -> tuple[dict[str, float], dict[str, int]]:
    g = x.dropna(subset=["Mode", "Gaji"])
    if g.empty:
        return {}, {}
    semua = g.groupby("Negara")["Gaji"].median().rename("m_all")
    per = g.groupby(["Negara", "Mode"])["Gaji"].agg(["median", "size"]).reset_index().join(semua, on="Negara")
    per = per[per["size"] >= N_MIN]
    per["idx"] = per["median"] / per["m_all"] * 100
    nilai, n = {}, {}
    for mode, t in per.groupby("Mode"):
        nilai[mode] = float((t["idx"] * t["size"]).sum() / t["size"].sum())
        n[mode] = int(t["size"].sum())
    return nilai, n


def kpi_tahun(x: pd.DataFrame) -> pd.DataFrame:
    """KPI K1–K4 untuk satu tahun (data sudah disaring), satu baris per mode."""
    m = x.dropna(subset=["Mode"])
    n_mode_total = len(m)
    s = m.dropna(subset=["JobSat"])
    idx, n_idx = _indeks_gaji(x)
    baris = []
    for mode in MODES:
        sm = s[s["Mode"] == mode]["JobSat"]
        n_js = len(sm)
        baris.append({
            "Mode": mode,
            "K1": (sm >= 7).mean() * 100 if n_js else np.nan,
            "K2": (sm <= 4).mean() * 100 if n_js else np.nan,
            "K3": idx.get(mode, np.nan),
            "K4": (m["Mode"] == mode).mean() * 100 if n_mode_total else np.nan,
            "n_K1": n_js, "n_K2": n_js, "n_K3": n_idx.get(mode, 0), "n_K4": n_mode_total,
            "n_mode": int((m["Mode"] == mode).sum()),
            "RataJobSat": sm.mean() if n_js else np.nan,
            "MedianGaji": m.loc[m["Mode"] == mode, "Gaji"].median(),
            "PakaiAI": m.loc[m["Mode"] == mode, "PakaiAI"].mean() * 100,
        })
    out = pd.DataFrame(baris).set_index("Mode")
    for k in KPI:
        out[f"S_{k}"] = [status(k, v, n) for v, n in zip(out[k], out[f"n_{k}"])]
    return out


def kpi_semua_tahun(df: pd.DataFrame) -> pd.DataFrame:
    """KPI per tahun × mode; tahun tanpa data mode kerja (2021) dilewati."""
    bagian = []
    for t, x in df.groupby("Tahun"):
        if x["Mode"].notna().sum() == 0:
            continue
        k = kpi_tahun(x).reset_index()
        k.insert(0, "Tahun", int(t))
        bagian.append(k)
    return pd.concat(bagian, ignore_index=True) if bagian else pd.DataFrame()


def layak(k: pd.DataFrame) -> pd.DataFrame:
    """Salinan tabel KPI dengan nilai ber-n < N_MIN dikosongkan (untuk tampilan dan grafik)."""
    k = k.copy()
    for c in KPI:
        k.loc[k[f"n_{c}"] < N_MIN, c] = np.nan
    return k


def skor_maks(k: pd.DataFrame) -> pd.Series:
    """Skor maksimum yang mungkin per mode: 2 × jumlah KPI yang dapat dinilai (bukan abu)."""
    return pd.Series({m: 2 * sum(k.loc[m, f"S_{c}"] != "abu" for c in KPI) for m in k.index})


def judul_pangsa(t: pd.DataFrame) -> str:
    """Judul insight grafik pangsa (K4) dari data: perubahan tahun pertama → terakhir yang layak."""
    t = t[t["n_K4"] >= N_MIN]
    pv = t.pivot(index="Tahun", columns="Mode", values="K4").dropna(how="all")
    if len(pv) < 2:
        return "Pangsa mode kerja: data belum cukup untuk melihat tren"
    a, b = pv.index.min(), pv.index.max()
    beda = (pv.loc[b] - pv.loc[a]).dropna()
    naik, turun = beda.idxmax(), beda.idxmin()
    teks = f"Pangsa mode kerja {a}–{b}: "
    bagian = []
    if beda[turun] <= -1:
        bagian.append(f"{turun} turun {fmt('K4', -beda[turun]).rstrip('%')} poin")
    if beda[naik] >= 1:
        bagian.append(f"{naik} naik {fmt('K4', beda[naik]).rstrip('%')} poin")
    teks += ", ".join(bagian) if bagian else "relatif stabil"
    besar = pv.loc[b].idxmax()
    if pv.loc[b, besar] >= 50:
        teks += f"; {besar} mayoritas"
    return teks


def skor_opsi(k: pd.DataFrame) -> pd.Series:
    """Hijau 2, kuning 1, merah 0; abu tidak dihitung."""
    bobot = {"hijau": 2, "kuning": 1, "merah": 0}
    return pd.Series({m: sum(bobot.get(k.loc[m, f"S_{c}"], 0) for c in KPI) for m in k.index})


def judul_insight(tahun: int, k: pd.DataFrame) -> str:
    """Judul yang menyatakan temuan, berubah mengikuti filter."""
    st = k[[f"S_{c}" for c in KPI]]
    if (st == "abu").all().all():
        return f"{tahun}: data tidak cukup untuk filter ini; longgarkan negara atau ukuran organisasi"
    dinilai = int((st != "abu").sum(axis=1).max())
    if dinilai < 2:
        return (f"{tahun}: hanya {dinilai} dari 4 KPI dapat dinilai untuk filter ini; "
                "belum cukup untuk memilih opsi, longgarkan negara atau ukuran organisasi")
    skor = skor_opsi(k)
    merah = (st == "merah").sum(axis=1)
    # Urutkan: skor tertinggi, lalu paling sedikit merah.
    urut = sorted(k.index, key=lambda m: (-skor[m], merah[m]))
    terbaik = urut[0]
    seri = [m for m in urut if skor[m] == skor[terbaik] and merah[m] == merah[terbaik]]
    hijau = int((st.loc[terbaik] == "hijau").sum())
    maks = int(skor_maks(k)[terbaik])
    dinilai_t = maks // 2
    if merah[terbaik] >= 2:
        nama = " dan ".join(seri)
        teks = (f"{tahun}: tidak ada opsi yang seimbang; skor tertinggi {nama} "
                f"({int(skor[terbaik])}/{maks}) pun kritis di {int(merah[terbaik])} KPI")
    elif len(seri) > 1:
        teks = (f"{tahun}: {' dan '.join(seri)} seri ({int(skor[terbaik])}/{maks}, "
                f"{hijau} dari {dinilai_t} KPI memenuhi target)")
    else:
        teks = f"{tahun}: {terbaik} paling seimbang ({hijau} dari {dinilai_t} KPI yang dapat dinilai memenuhi target)" if dinilai_t < 4 else f"{tahun}: {terbaik} paling seimbang ({hijau} dari 4 KPI memenuhi target)"
    terburuk = max((m for m in urut if m not in seri), key=lambda m: merah[m], default=None)
    if terburuk is not None and merah[terburuk] > 0 and merah[terbaik] < 2:
        teks += f"; {terburuk} kritis di {int(merah[terburuk])} KPI"
    if (st[["S_K1", "S_K2"]] == "abu").all().all():
        teks += " · kepuasan baru tersedia sejak 2024"
    return teks


def fmt(kode: str, nilai: float | None) -> str:
    if nilai is None or (isinstance(nilai, float) and np.isnan(nilai)):
        return "—"
    d = KPI[kode]
    s = f"{nilai:,.{d.desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s + d.satuan

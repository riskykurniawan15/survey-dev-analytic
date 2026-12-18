import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dashboard"))
import kpi as K  # noqa: E402


BATAS = [
    ("K1", 70.0, "hijau"), ("K1", 69.9, "kuning"), ("K1", 65.0, "kuning"), ("K1", 64.9, "merah"),
    ("K2", 10.0, "hijau"), ("K2", 10.1, "kuning"), ("K2", 13.0, "kuning"), ("K2", 13.1, "merah"),
    ("K3", 95.0, "hijau"), ("K3", 110.0, "hijau"), ("K3", 94.9, "kuning"), ("K3", 110.1, "kuning"),
    ("K3", 85.0, "kuning"), ("K3", 120.0, "kuning"), ("K3", 84.9, "merah"), ("K3", 120.1, "merah"),
    ("K4", 30.0, "hijau"), ("K4", 29.9, "kuning"), ("K4", 20.0, "kuning"), ("K4", 19.9, "merah"),
]


class _dekat(float):
    """Pembanding float dengan toleransi relatif 1e-9 (setara pytest.approx)."""
    def __eq__(self, lain):
        return abs(float(lain) - float(self)) <= 1e-9 * max(1.0, abs(float(self)))
    __hash__ = float.__hash__


def _contoh():
    baris = []
    # negara A: 40 Kantor gaji 50, 40 Remote gaji 100 -> median semua 75
    for mode, gaji, js in [("Kantor", 50.0, 4), ("Remote", 100.0, 8)]:
        for i in range(40):
            baris.append({"Tahun": 2026, "Mode": mode, "Gaji": gaji, "JobSat": js if i < 30 else 9,
                          "Negara": "A", "UkuranOrg": "Kecil (< 100)", "PakaiAI": 1.0})
    # negara B kecil (n < 30 per mode): tidak ikut K3
    for i in range(5):
        baris.append({"Tahun": 2026, "Mode": "Hybrid", "Gaji": 999.0, "JobSat": 7,
                      "Negara": "B", "UkuranOrg": "Besar (1.000–9.999)", "PakaiAI": 0.0})
    return pd.DataFrame(baris)


class UjiKPI(unittest.TestCase):
    def test_batas_status(self):
        for kode, nilai, harap in BATAS:
            assert K.status(kode, nilai, 100) == harap, (kode, nilai)

    def test_data_tidak_cukup_abu(self):
        assert K.status("K1", 80.0, 29) == "abu"
        assert K.status("K3", np.nan, 500) == "abu"

    def test_kpi_tahun_nilai(self):
        k = K.kpi_tahun(_contoh())
        assert k.loc["Kantor", "K1"] == _dekat(10 / 40 * 100)   # 10 jawaban 9
        assert k.loc["Kantor", "K2"] == _dekat(30 / 40 * 100)   # 30 jawaban 4
        assert k.loc["Remote", "K1"] == _dekat(100.0)
        assert k.loc["Kantor", "K3"] == _dekat(50 / 75 * 100)
        assert k.loc["Remote", "K3"] == _dekat(100 / 75 * 100)
        assert np.isnan(k.loc["Hybrid", "K3"])                           # negara B n < 30
        assert k.loc["Hybrid", "K4"] == _dekat(5 / 85 * 100)
        assert k.loc["Hybrid", "S_K1"] == "abu"                          # n = 5

    def test_saring_dan_judul(self):
        df = _contoh()
        assert len(K.saring(df, negara="B")) == 5
        k = K.kpi_tahun(df)
        judul = K.judul_insight(2026, k)
        assert judul.startswith("2026:") and "paling seimbang" in judul

    def test_judul_tidak_memilih_opsi_jika_hanya_satu_kpi_dinilai(self):
        k = K.kpi_tahun(_contoh())
        for c in K.KPI:
            k[f"S_{c}"] = "abu"
        k["S_K4"] = ["hijau", "merah", "kuning"]
        judul = K.judul_insight(2026, k)
        assert "paling seimbang" not in judul and "1 dari 4" in judul

    def test_judul_jujur_saat_semua_opsi_kritis(self):
        k = K.kpi_tahun(_contoh())
        k["S_K1"], k["S_K2"], k["S_K3"] = "merah", "merah", "merah"
        k["S_K4"] = ["hijau", "hijau", "merah"]
        judul = K.judul_insight(2026, k)
        assert "tidak ada opsi yang seimbang" in judul
        assert "paling seimbang" not in judul

    def test_layak_mengosongkan_nilai_sampel_kecil(self):
        k = K.kpi_tahun(_contoh())
        lk = K.layak(k)
        assert pd.isna(lk.loc["Hybrid", "K1"])            # n = 5
        assert lk.loc["Kantor", "K4"] == k.loc["Kantor", "K4"]

    def test_skor_maks_mengikuti_kpi_yang_dinilai(self):
        k = K.kpi_tahun(_contoh())
        for c in K.KPI:
            k[f"S_{c}"] = "hijau"
        k.loc["Remote", ["S_K1", "S_K2"]] = "abu"
        m = K.skor_maks(k)
        assert m["Kantor"] == 8 and m["Remote"] == 4

    def test_judul_pangsa_dihitung_dari_data(self):
        t = pd.DataFrame({"Tahun": [2022] * 3 + [2026] * 3, "Mode": K.MODES * 2,
                          "K4": [10, 20, 70, 10, 60, 30], "n_K4": [500] * 6})
        j = K.judul_pangsa(t)
        assert "Remote turun 40,0 poin" in j and "Hybrid naik 40,0 poin" in j and "Hybrid mayoritas" in j
        t2 = t.assign(K4=[10, 60, 30, 10, 20, 70])        # arah terbalik → judul ikut terbalik
        assert "Remote naik" in K.judul_pangsa(t2)

    def test_data_nyata_2026_sesuai_spesifikasi(self):
        """Nilai di dashboard harus sama dengan pratinjau scorecard di lembar spesifikasi."""
        if not K.DATA.exists():
            raise unittest.SkipTest("data olahan belum dibuat (jalankan scripts/harmonisasi.py)")
        k = K.kpi_tahun(K.muat().query("Tahun == 2026"))
        assert round(k.loc["Kantor", "K1"], 1) == 65.4
        assert round(k.loc["Hybrid", "K3"], 1) == 99.9
        assert round(k.loc["Remote", "K4"], 1) == 31.2
        assert list(k.loc["Kantor", ["S_K1", "S_K2", "S_K3", "S_K4"]]) == ["kuning", "merah", "merah", "merah"]


if __name__ == "__main__":
    unittest.main()

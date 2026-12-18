# Survey Dev Analytic

Dashboard analisis Stack Overflow Developer Survey. Aplikasi Streamlit ini punya dua halaman (menu di sidebar):

1. **Survei Pengembang 2025 (Tugas 1–5)**: membaca subset `so_dev_survey.csv`, menyimpannya ke SQLite, lalu menampilkan ringkasan, kompensasi, teknologi, adopsi AI, uji hipotesis mode kerja, regresi, dan clustering.
2. **Kebijakan Mode Kerja 2022–2026 (Tugas 6)**, di `/kebijakan`: dashboard keputusan untuk memilih kebijakan mode kerja (A Kantor penuh, B Hybrid, C Remote-first) dengan empat KPI dari survei multi-tahun. Rinciannya ada di bagian [Kebijakan Mode Kerja](#kebijakan-mode-kerja--tugas-6).

## Requirement

- Windows, macOS, atau Linux
- Python 3.11 atau lebih baru
- Koneksi internet saat instalasi paket

Paket Python yang dipakai:

| Paket | Versi minimum |
| --- | --- |
| pandas | 2.2 |
| plotly | 5.24 |
| streamlit | 1.40 |
| matplotlib | 3.8 |
| numpy | 2.0 |
| scipy | 1.13 |
| statsmodels | 0.14 |
| scikit-learn | 1.7 |
| threadpoolctl | 3.1 |

Daftar lengkap ada di `dashboard/requirements.txt`.

Berkas data `so_dev_survey.csv` harus berada di folder yang sama dengan folder `dashboard`. Halaman kebijakan membaca `data/olah/responden_2021_2026.csv.gz` (sudah ada di repositori). Aplikasi membuat `dashboard/survey.db` sendiri saat pertama kali dijalankan, dan membangun ulang database jika CSV lebih baru.

## Instalasi

Dari folder proyek ini:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
```

Di macOS atau Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r dashboard/requirements.txt
```

## Menjalankan

### Docker Compose

Pasang Docker Engine dengan Compose v2 atau Docker Desktop, lalu jalankan dari folder proyek:

```bash
docker compose up -d --build --wait
```

Buka http://localhost:8501. Container memakai Python 3.11, berjalan sebagai pengguna non-root, dan menyediakan health check Streamlit. Tidak perlu memasang Python di komputer host.

CSV lokal dipasang read-only ke container. SQLite dibuat otomatis di dalam container dan dapat dibangun ulang dari CSV ketika container dibuat ulang; database lokal di host tidak dipakai atau diubah. Setelah mengganti CSV, jalankan `docker compose restart dashboard`. Setelah mengubah kode atau dependensi, ulangi perintah build di atas.

```bash
docker compose logs -f dashboard
docker compose down
```

Jika port 8501 sudah dipakai, buat berkas `.env` di folder proyek berisi `APP_PORT=8502`, lalu jalankan ulang Compose dan buka http://localhost:8502. Port secara default hanya dibuka di komputer lokal.

Konfigurasi mengikuti [panduan Docker Compose](https://docs.docker.com/compose/gettingstarted/) dan [deployment Streamlit dengan Docker](https://docs.streamlit.io/deploy/tutorials/docker).

### Python lokal

Windows:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

macOS atau Linux:

```bash
.venv/bin/python -m streamlit run dashboard/app.py
```

Buka http://localhost:8501. Filter di samping yang dikosongkan berarti semua nilai pada kolom itu ikut dihitung.

Di tab **Ringkasan** ada tombol unduh PNG. Tanpa filter, gambar memakai judul, label, satuan, dan warna yang sama dengan laporan. Filter mengubah angka di dalam gambar.

Tab **Uji hipotesis** memakai data dan filter yang sama. Isinya: one-sample t-test kepuasan versus 7, Welch/independent t-test Remote versus Kantor, ANOVA + Tukey tiga mode kerja, serta ANOVA pelengkap pada log-gaji. Di tab itu juga ada tombol unduh PNG (boxplot, mean±SD, Q–Q, Tukey, median gaji) dengan judul dan gaya yang sama dengan laporan uji hipotesis.

## Clustering — Tugas 5

Tab **Clustering** mengintegrasikan pengolahan dan grafik Bagian A/B. Pilih sumber, lalu aktifkan **Tampilkan analisis clustering**. Penghitungan tidak berjalan selama opsi ini belum aktif. Hasil disimpan dalam cache berdasarkan data, bagian, dan opsi kestabilan.

- **B — sampel laporan tanpa filter**: tiga fitur `work_exp`, `log_gaji`, `job_sat`, dengan seleksi kasus lengkap identik Tugas 4 (995 kasus pada CSV saat laporan dibuat). Mode kerja hanya untuk validasi eksternal. YearsCode hanya persyaratan kelengkapan kohor warisan, bukan fitur clustering.
- **B — mengikuti filter sidebar**: seleksi kasus lengkap dan seluruh perhitungan diulang pada responden terfilter. Minimum 100 kasus, tiga fitur bervariasi, dan enam profil unik. Nama segmen mendeskripsikan centroid pada data aktif. K tetap 4 sebagai referensi laporan; periksa ulang indikator untuk penggunaan pada sampel baru. Bila hanya satu mode tersisa, uji chi-kuadrat tidak dijalankan.
- **A — pengguna ilustratif**: 30 pengguna Tabel 5.30, tiga fitur sesi/durasi/fitur, K = 3; tidak mengikuti filter sidebar.

Kandidat K = 2–6 dievaluasi memakai WCSS, silhouette, CH, dan DB. Tersedia empat linkage, ARI, silhouette anggota, indeks profil, dan pembanding tanpa z-score. Opsi kestabilan menjalankan 30 seed serta 100 bootstrap untuk B dengan scaler di-fit ulang tiap resampel. Tanpa opsi itu, hasil tidak mengklaim uji kestabilan sudah dijalankan. Grafik alokasi pada tab mengikuti input; PNG laporan memakai profil ilustratif baku A (8, 20, 6) atau B (13 tahun, USD 92.812, kepuasan 8).

Bagian unduhan menyediakan PNG, alokasi JSON, dan ZIP berisi CSV hasil, metadata, serta gambar. Arsip anggota memakai ID lokal; untuk publikasi gunakan hasil agregat. JobSat ikut membentuk cluster, sehingga perbedaannya bukan validasi independen atau prediksi kepuasan.

Sumber bersama:

- [clustering.py](dashboard/clustering.py): penyiapan data, perhitungan, alokasi, dan CLI ekspor.
- [gambar_clustering.py](dashboard/gambar_clustering.py): generator PNG yang sama untuk dashboard dan laporan.
- [tampilan_clustering.py](dashboard/tampilan_clustering.py): tampilan dan unduhan Streamlit.

Ekspor mandiri dari folder proyek (hasil baku di `laporan/clustering/B/`):

```powershell
.\.venv\Scripts\python.exe dashboard\clustering.py --bagian B
.\.venv\Scripts\python.exe dashboard\clustering.py --bagian A
```

Tambahkan `--output "lokasi/folder/B"` untuk menentukan tujuan, atau `--tanpa-stabilitas` untuk eksplorasi cepat. Skrip pada folder tugas juga meneruskan pemanggilan ke sumber bersama ini; angka dan grafik tidak dibaca dari PNG atau CSV laporan yang statis.

Uji regresi numerik, bootstrap, alokasi, filter, PNG, dan arsip unduhan (menggunakan CSV lokal yang sama dengan laporan):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Kebijakan Mode Kerja — Tugas 6

Halaman `/kebijakan` menjawab pertanyaan: kebijakan mode kerja mana yang paling seimbang bagi pengembang profesional? Opsinya A Kantor penuh, B Hybrid, dan C Remote-first. Ada empat KPI per opsi dan per tahun:

| KPI | Rumus | Target |
| --- | --- | --- |
| K1 Tingkat puas | JobSat ≥ 7 / yang menjawab JobSat × 100% | ≥ 70% |
| K2 Tingkat kurang puas | JobSat ≤ 4 / yang menjawab JobSat × 100% | ≤ 10% |
| K3 Indeks gaji pasar | median gaji mode ÷ median semua mode di negara yang sama × 100 (berbobot n; negara n ≥ 30 per mode) | 95–110 |
| K4 Pangsa talenta | responden dengan mode ini / yang menjawab mode kerja × 100% | ≥ 30% |

Status bernilai hijau, kuning, merah, atau abu. Abu berarti n < 30 atau data belum dikumpulkan; JobSat baru tersedia sejak 2024.

Sumber kode:

- [dashboard/kpi.py](dashboard/kpi.py): definisi KPI, aturan status, skor opsi, dan judul insight.
- [dashboard/kebijakan.py](dashboard/kebijakan.py): tampilan halaman. Warnanya mengikuti tema aplikasi (gelap atau terang).
- [scripts/](scripts/): penyiapan data multi-tahun dan pemeriksaan kolom, nilai, baseline KPI, serta kepekaan ambang status.

Data olahan `data/olah/responden_2021_2026.csv.gz` (3,3 MB) sudah ada di repositori, jadi dashboard langsung bisa dijalankan. Data mentah survei 2021–2026 (sekitar 740 MB) tidak disimpan di repositori. Untuk membangun ulang data olahan, unduh data mentah dari arsip resmi [StackExchange/Survey](https://github.com/StackExchange/Survey) (lisensi ODbL):

```bash
for y in 2021 2022 2023 2024 2025; do
  mkdir -p data/raw/$y
  curl -L -o data/raw/$y/results.csv \
    https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive/$y/results.csv
done
mkdir -p data/raw/2026
curl -L -o data/raw/2026/results.csv \
  https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive/2026/survey_results_public.csv
```

Setelah itu jalankan:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\harmonisasi.py         # -> data/olah/responden_2021_2026.csv.gz
.\.venv\Scripts\python.exe -X utf8 scripts\baseline_kpi.py        # baseline KPI per tahun
```

Laporan tugas (spesifikasi, analisis pendukung, wireframe, dan tangkapan layar) disimpan terpisah dari repositori ini.

Uji KPI (`tests/test_kpi.py`) ikut berjalan lewat perintah `unittest discover` di atas.

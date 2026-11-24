# Survey Dev Analytic

Dashboard analisis subset Stack Overflow Developer Survey. Aplikasi membaca `so_dev_survey.csv`, menyimpannya ke SQLite, lalu menampilkan ringkasan, kompensasi, teknologi, adopsi AI, uji hipotesis mode kerja, regresi, dan clustering.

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

Berkas data `so_dev_survey.csv` harus berada di folder yang sama dengan folder `dashboard`. Aplikasi membuat `dashboard/survey.db` sendiri saat pertama kali dijalankan, dan membangun ulang database jika CSV lebih baru.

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

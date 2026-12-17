# EAS SPS PINN — Gas Sensor Array Signal Processing & Modelling

Repository proyek EAS Sistem Pengolahan Sinyal (SPS) kelompok 9. Proyek ini menggabungkan pemrosesan sinyal, identifikasi sistem, inverse problem, continuous-time Physics-Informed Neural Network (PINN), serta analisis bonus sensor drift pada larik sensor gas metal-oxide (MOX).

## Isi repository

- **Dashboard Streamlit** untuk menelusuri hasil eksperimen yang sudah tersimpan.
- **Source code** pemrosesan sinyal dan model PINN.
- **Hasil eksperimen** dalam JSON, CSV, NPZ, dan checkpoint model.
- **Dataset UCI 308** dan cache hasil preprocessing UCI 322.
- **Laporan IEEE** final beserta source LaTeX dan gambar.
- **PDF presentasi proyek** sebagai berkas sementara; ganti file di `presentation/` dengan versi revisi sebelum final push.

## Ringkasan bagian proyek

| Bagian laporan | Topik | Dataset |
|---|---|---|
| Part 1 | Preprocessing, PSD, FIR anti-aliasing, turunan, respons tangga, flow modulation | UCI 322 dan UCI 308 |
| Part 2 (P1) | Identifikasi sistem sensor dan chamber menggunakan PINN | UCI 322 |
| Part 3 (P2) | Inversi konsentrasi dengan data-driven dan physics-informed loss | UCI 322 |
| Part 4 (P3) | Continuous-time PINN, estimasi konstanta waktu, dan validasi frekuensi | UCI 308 |
| Bonus | Analisis drift dan generalisasi lintas batch | UCI 270 |

## Struktur folder

```text
.
├── app.py
├── requirements.txt
├── requirements-dashboard.txt
├── README.md
├── README_DASHBOARD.md
├── DATASET_SETUP.md
├── SOURCE_CODE_GUIDE.md
├── MANIFEST_SHA256.csv
├── audit/
├── code/
│   ├── core/                   # Modul Part 1 dan Part 2/P1
│   ├── part3/                  # Runner P2 dan aset model/cache yang dibekukan
│   ├── part4/                  # Implementasi P3
│   ├── bonus/                  # Implementasi final bonus UCI 270
│   └── build_submission_json.py
├── datasets/
│   ├── uci308/                 # Raw data dan features UCI 308
│   ├── uci322/                 # README sumber data; raw files tidak disertakan
│   └── uci270/                 # README sumber data; raw batches tidak disertakan
├── processed/uci322/           # Cache 1 Hz dan metadata UCI 322
├── results/                    # Hasil eksperimen final
├── figures/                    # Visualisasi hasil
├── report/                     # PDF laporan IEEE final
├── report_latex/               # Source LaTeX dan semua gambar laporan
└── presentation/               # PDF presentasi yang tersedia saat ini
```

## Menjalankan dashboard

Dashboard hanya membaca hasil eksperimen yang sudah disimpan. Dashboard **tidak melatih ulang model**.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

Buka alamat yang ditampilkan Streamlit, umumnya `http://localhost:8501`.

Untuk memasang seluruh dependensi eksperimen dan dashboard sekaligus, gunakan:

```powershell
python -m pip install -r requirements.txt
```

## Menjalankan ulang eksperimen

Setiap bagian memiliki satu perintah utama yang menjalankan pipeline, menyimpan tabel/figur, dan memperbarui JSON sesuai Lampiran A. Jalankan dari root repository menggunakan Python 3.10+ dan dependensi pada `requirements.txt`.

### Bagian 1 — Prapemrosesan dan analisis sinyal

Unduh `ethylene_CO.txt` dan `ethylene_methane.txt` dari UCI 322, lalu letakkan di `datasets/uci322/`. Setelah itu:

```powershell
python tools/run_part1.py
```

Runner menjalankan validasi data, interpolasi grid 100 Hz, PSD Welch, FIR dua tahap dan desimasi, turunan Savitzky–Golay, respons tangga, analisis UCI 308, serta pembaruan `part1_metrics.json`. Raw UCI 270 tidak diperlukan untuk Bagian 1 dan validasinya dilewati.

### Bagian 2 — P1: Identifikasi sistem

Menggunakan cache 1 Hz yang sudah disertakan:

```powershell
python tools/run_part2.py
```

Default menjalankan 300 epoch, konfigurasi utama W=300 s, ablasi W=600 s, seed 2026, menyimpan checkpoint `results/part2/part2_models.pt`, dan memperbarui `part2_metrics.json`. Opsi seperti `--epochs`, `--window`, `--window2`, dan `--skip-ablation` dapat digunakan untuk pengujian cepat.

### Bagian 3 — P2: Inverse problem

```powershell
python tools/run_part3.py
```

Runner otomatis memakai checkpoint P1 terbaru jika tersedia (atau checkpoint beku yang disertakan), lalu menjalankan dua dataset, tiga fraksi label, lima nilai lambda, dan tiga seed (90 konfigurasi), termasuk baseline physics-only serta rerata dan simpangan baku antar-seed. Hasil native dua dataset, tabel grid, prediksi, heatmap, plot estimasi, dan JSON ringkas sesuai Lampiran A dikumpulkan ke folder repository. Default `--epochs 24` mereproduksi pengaturan eksperimen yang dipakai dalam hasil proyek.

### Bagian 4 — P3: PINN waktu-kontinu

```powershell
python tools/run_part4.py
```

Default menjalankan sampel 3, 35, dan 57 dengan 1.000 langkah, `tau_min=0.2 s`, serta lambda multiplier 50. Hasil sensor, konstanta waktu, validasi frekuensi, tabel, figur, dan `part4_results.json` diperbarui.

### Bonus — Drift UCI 270

Setelah mengunduh `batch1.dat` sampai `batch10.dat` ke `datasets/uci270/`:

```powershell
python tools/run_bonus.py
```

### Validasi API dan berkas luaran

Jalankan pemeriksaan ringan tanpa melatih ulang model:

```powershell
python -m unittest discover -s tests -v
python tools/validate_submission.py
```

Untuk membangun ulang empat JSON dari hasil native yang sudah tersimpan:

```powershell
python code/build_submission_json.py
```

## Catatan antarmuka implementasi

Modul EAS menyebut starter kit (`eas_data.py`, `eas_physics.py`, dan `eas_pinn.py`), tetapi starter kit tersebut tidak dibagikan kepada kelompok. Implementasi ini karena itu mengikuti persamaan, pembagian data, nama komponen, dan skema JSON yang dinyatakan secara eksplisit pada modul EAS.

- `code/core/eas_physics.py`: `chamber_response`, `MOXArray.simulate`, dan `MOXArray.residual`.
- `code/core/eas_pinn.py`: P1 serta façade `part3(...)` untuk memanggil implementasi P2.
- `code/part3/code/eas_pinn_part3.py`: estimator P2, grid eksperimen, baseline, dan fungsi `part3(...)`.
- `code/part4/code/eas_pinn_part4.py`: P3 dengan turunan `torch.autograd.grad`.

Signature `part3(...)` yang didokumentasikan merupakan API repository ini. Karena starter kit asli tidak tersedia, kelompok tidak mengklaim signature tersebut identik dengan file starter yang tidak pernah diterima. Fungsi dan persamaan diuji melalui unit test repository.

## Hasil dan laporan

- Laporan terintegrasi: [`report/EAS_SPS_Final_Report_IEEE.pdf`](report/EAS_SPS_Final_Report_IEEE.pdf).
- Source laporan: [`report_latex/main.tex`](report_latex/main.tex). Blok identitas tiga penulis sudah disusun dalam tiga kolom sejajar; PDF tetap 8 halaman dan isi per halaman tidak berubah.
- PDF presentasi sementara: [`presentation/EAS_SPS_PINN_Project_Presentation.pdf`](presentation/EAS_SPS_PINN_Project_Presentation.pdf). Tim akan mengganti file ini dengan PDF presentasi revisi menggunakan nama/lokasi yang sama sebelum push final.
- Hasil utama Part 1–4: folder `results/`.
- Gambar hasil: folder `figures/`.
- Audit metodologi dan batasan: [`audit/AUDIT_FINAL.md`](audit/AUDIT_FINAL.md).

Untuk mengompilasi ulang laporan pada Windows, pasang MiKTeX atau TeX Live, lalu jalankan dari PowerShell:

```powershell
Set-Location report_latex
.\build_report.ps1
Set-Location ..
```

PDF kompilasi akan dibuat sebagai `report_latex/main.pdf`. PDF laporan final yang disertakan berada di folder `report/`.

## Dataset dan reproduksibilitas

- **UCI 322:** cache 1 Hz dan metadata disertakan. Raw text files tidak disertakan; diperlukan untuk mengulang preprocessing penuh dari 100 Hz.
- **UCI 308:** `rawdata.csv.gz` dan `features.csv` disertakan.
- **UCI 270:** raw batch files tidak disertakan; diperlukan untuk menjalankan ulang analisis bonus.

Dashboard tetap dapat dibuka tanpa mengunduh raw UCI 322 dan UCI 270 karena menggunakan hasil eksperimen yang sudah tersimpan.

## Catatan interpretasi ilmiah

- Lag korelasi silang Part 1 merupakan lag dinamis efektif, bukan transport delay murni.
- Pada Part 2/P1, sensor ethylene–CO 9, 10, dan 13 memiliki test R² negatif.
- Pada Part 3/P2, lambda dipilih menggunakan validation; label test tidak digunakan untuk training atau early stopping.
- Pada Part 4/P3, eksperimen hanya mencakup tiga sampel UCI 308. R² mengukur kecocokan respons sensor, bukan akurasi konsentrasi laten karena ground truth `u(t)` tidak tersedia.
- Bonus UCI 270 bersifat batch-transductive, bukan adaptasi online per sampel. Kinerja decoder fisika tidak unggul pada semua gas; ethanol merupakan kasus kegagalan yang perlu dibahas.

## Integritas berkas

`MANIFEST_SHA256.csv` berisi ukuran dan SHA-256 file repository (kecuali file manifest itu sendiri). Untuk memperbaruinya setelah mengubah file, jalankan:

```powershell
python tools/update_manifest.py
```

Sebelum push final, ikuti [`PRE_PUSH_CHECKLIST.md`](PRE_PUSH_CHECKLIST.md), terutama untuk mengganti presentasi dan memperbarui manifest.

## Push ke GitHub

Buat repository kosong di GitHub, lalu jalankan dari folder repository ini:

```powershell
git init
git add .
git status
git commit -m "Initial commit: EAS SPS PINN project"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

Ganti URL remote dengan URL repository GitHub milik kelompok. Periksa `git status` sebelum commit untuk memastikan file lokal seperti `.venv/` tidak ikut terunggah.

**Sebelum repository dibuat public:** PDF dan source LaTeX laporan memuat nama serta NRP penulis. Pastikan semua anggota setuju identitas tersebut dipublikasikan; jika tidak, gunakan repository private atau siapkan salinan publik yang sudah disamarkan.

## Catatan lisensi

Repository ini belum menetapkan lisensi open-source. Sebelum menjadikannya public, kelompok perlu menyepakati lisensi kode dan memastikan hak distribusi untuk materi/dataset yang disertakan.

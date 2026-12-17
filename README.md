# EAS SPS PINN

**Physics-Informed Neural Network untuk Sinyal Larik Sensor Gas: Pemrosesan, Identifikasi, Inversi, dan Model Waktu-Kontinu**

Repository ini berisi implementasi, hasil eksperimen, dashboard, dan dokumen akhir proyek **EAS Sistem Pengolahan Sinyal (SPS), Kelompok 9** dari Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (ITS).

Proyek mengkaji sinyal dari larik sensor gas *metal-oxide semiconductor* (MOX) melalui pemrosesan sinyal digital dan tiga pendekatan *Physics-Informed Neural Network* (PINN). Analisis tambahan dilakukan untuk mempelajari sensor drift lintas batch.

<p align="center">
  <a href="report/EAS_SPS_Final_Report_IEEE.pdf"><strong>Laporan IEEE</strong></a>
  &nbsp;·&nbsp;
  <a href="presentation/EAS_SPS_PINN_Project_Presentation.pdf"><strong>Presentasi</strong></a>
  &nbsp;·&nbsp;
  <a href="README_DASHBOARD.md"><strong>Panduan Dashboard</strong></a>
  &nbsp;·&nbsp;
  <a href="DATASET_SETUP.md"><strong>Panduan Dataset</strong></a>
</p>

---

## Daftar isi

- [Gambaran proyek](#gambaran-proyek)
- [Ruang lingkup eksperimen](#ruang-lingkup-eksperimen)
- [Dataset](#dataset)
- [Hasil utama](#hasil-utama)
- [Struktur repository](#struktur-repository)
- [Persiapan lingkungan](#persiapan-lingkungan)
- [Menjalankan dashboard](#menjalankan-dashboard)
- [Menjalankan eksperimen](#menjalankan-eksperimen)
- [Pengujian dan validasi](#pengujian-dan-validasi)
- [Reproduksibilitas dan batasan data](#reproduksibilitas-dan-batasan-data)
- [Catatan metodologis](#catatan-metodologis)
- [Dokumentasi dan integritas berkas](#dokumentasi-dan-integritas-berkas)
- [Lisensi dan penggunaan](#lisensi-dan-penggunaan)

## Gambaran proyek

Larik sensor MOX menghasilkan respons yang dipengaruhi oleh konsentrasi gas, dinamika sensor, kondisi chamber, serta perubahan baseline. Karena itu, proyek ini tidak hanya memproses sinyal, tetapi juga menghubungkan karakteristik dinamis sensor dengan model berbasis fisika.

Alur pekerjaan terdiri atas empat bagian utama dan satu analisis bonus:

1. **Pemrosesan sinyal:** menyiapkan data pada grid waktu seragam, menganalisis *power spectral density* (PSD), merancang filter FIR anti-aliasing, menghitung turunan sinyal, serta mengkaji respons tangga dan modulasi aliran.
2. **Identifikasi sistem (P1):** mengestimasi parameter dinamis sensor dan chamber menggunakan model PINN dengan integrasi ODE yang terdiferensiasi.
3. **Inverse problem (P2):** mengestimasi konsentrasi gas dengan menggabungkan *data-driven loss* dan residual fisika diskret.
4. **Model waktu-kontinu (P3):** menggunakan turunan otomatis (*automatic differentiation*) untuk mengestimasi konstanta waktu dan mengevaluasi respons sensor.
5. **Analisis bonus:** mengevaluasi pola drift dan generalisasi lintas batch pada dataset UCI 270.

## Ruang lingkup eksperimen

| Bagian | Fokus | Metode dan keluaran utama | Dataset |
|---|---|---|---|
| Part 1 | Pemrosesan sinyal | Grid seragam, PSD Welch, FIR anti-aliasing dan desimasi, turunan Savitzky–Golay, respons tangga, dan analisis flow modulation | UCI 322, UCI 308 |
| Part 2 / P1 | Identifikasi sistem | PINN untuk dinamika sensor dan chamber; estimasi parameter serta analisis ablasi | UCI 322 |
| Part 3 / P2 | Inversi konsentrasi | Kombinasi loss data dan residual fisika; eksperimen fraksi label, nilai lambda, dan beberapa seed | UCI 322 |
| Part 4 / P3 | PINN waktu-kontinu | Residual ODE kontinu, `torch.autograd`, estimasi konstanta waktu, dan validasi frekuensi | UCI 308 |
| Bonus | Sensor drift | Evaluasi decoder hukum pangkat dan adaptasi drift antar-batch | UCI 270 |

## Dataset

Proyek menggunakan tiga dataset dari **UCI Machine Learning Repository**. Tidak semua file mentah dimasukkan ke GitHub: file UCI 322 berukuran sangat besar, sedangkan file batch UCI 270 disediakan sebagai unduhan tambahan. **Ikuti petunjuk di bawah ini jika ingin menjalankan ulang pipeline dari data mentah.** Jika hanya ingin membuka dashboard atau melihat hasil eksperimen yang sudah tersedia, kamu tidak perlu mengunduh raw dataset UCI 322 dan UCI 270.

| Dataset | Isi dan peran dalam proyek | Status di repository | Sumber resmi |
|---|---|---|---|
| UCI 322 — *Gas Sensor Array Under Dynamic Gas Mixtures* | Dua rekaman dinamis, 16 sensor, sampling 100 Hz; dipakai untuk Part 1–3 | Cache 1 Hz dan metadata tersedia. Dua file mentah tidak disertakan. | [Halaman UCI 322](https://archive.ics.uci.edu/dataset/322/gas%2Bsensor%2Barray%2Bunder%2Bdynamic%2Bgas%2Bmixtures) · [Unduh ZIP resmi](https://archive.ics.uci.edu/static/public/322/gas%2Bsensor%2Barray%2Bunder%2Bdynamic%2Bgas%2Bmixtures.zip) |
| UCI 308 — *Gas Sensor Array Under Flow Modulation* | 58 rekaman, 16 sensor, 25 Hz, 300 s; dipakai untuk analisis flow modulation dan Part 4 | File `rawdata.csv.gz` dan `features.csv` sudah disertakan di `datasets/uci308/`. Tidak perlu mengunduh ulang. | [Halaman UCI 308](https://archive.ics.uci.edu/dataset/308/gas%2Bsensor%2Barray%2Bunder%2Bflow%2Bmodulation) |
| UCI 270 — *Gas Sensor Array Drift at Different Concentrations* | 13.910 sampel, 128 fitur, 6 gas, 10 batch; dipakai untuk analisis bonus drift | Hasil analisis tersedia. Sepuluh file batch mentah tidak disertakan. | [Halaman UCI 270](https://archive.ics.uci.edu/dataset/270/gas%2Bsensor%2Barray%2Bdrift%2Bat%2Bdifferent%2Bconcentrations) · [Unduh ZIP resmi](https://archive.ics.uci.edu/static/public/270/gas%2Bsensor%2Barray%2Bdrift%2Bdataset%2Bat%2Bdifferent%2Bconcentrations.zip) |

### A. Mengunduh dan memasang raw UCI 322 (wajib untuk mengulang Part 1 dari data mentah)

1. Buka [halaman resmi UCI 322](https://archive.ics.uci.edu/dataset/322/gas%2Bsensor%2Barray%2Bunder%2Bdynamic%2Bgas%2Bmixtures), lalu klik **Download**, atau gunakan [tautan ZIP resmi UCI 322](https://archive.ics.uci.edu/static/public/322/gas%2Bsensor%2Barray%2Bunder%2Bdynamic%2Bgas%2Bmixtures.zip).
2. Tunggu unduhan selesai. Arsip ZIP sekitar 351,9 MB; setelah diekstrak, dua file teksnya masing-masing berukuran sekitar 613 MB dan 609 MB. Pastikan ruang penyimpanan mencukupi.
3. Klik kanan ZIP → **Extract All**. Di dalam hasil ekstraksi, cari tepat dua file berikut (jangan tertukar dengan file atau folder lain):
   - `ethylene_CO.txt`
   - `ethylene_methane.txt`
4. Di folder proyek, buka `datasets/uci322/`. Jika folder belum ada, buat folder dengan nama tersebut.
5. Salin **kedua file `.txt` langsung ke dalam `datasets/uci322/`**, bukan ke subfolder tambahan. Struktur akhirnya harus persis seperti ini:

```text
EAS_SPS_PINN/
└── datasets/
    └── uci322/
        ├── README.md
        ├── ethylene_CO.txt
        └── ethylene_methane.txt
```

6. Dari PowerShell yang dibuka pada root repository, periksa keberadaan file:

```powershell
Test-Path .\datasets\uci322\ethylene_CO.txt
Test-Path .\datasets\uci322\ethylene_methane.txt
Get-Item .\datasets\uci322\ethylene_CO.txt, .\datasets\uci322\ethylene_methane.txt |
    Select-Object Name, Length
```

Dua perintah `Test-Path` harus menghasilkan `True`, dan ukuran file tidak boleh 0 byte. Jika hasilnya `False`, periksa kembali nama file dan pastikan file tidak tersimpan di `datasets/uci322/uci322/` atau folder bertingkat lainnya.

### B. Mengunduh dan memasang raw UCI 270 (wajib hanya untuk mengulang analisis bonus)

1. Buka [halaman resmi UCI 270](https://archive.ics.uci.edu/dataset/270/gas%2Bsensor%2Barray%2Bdrift%2Bat%2Bdifferent%2Bconcentrations), lalu klik **Download**, atau gunakan [tautan ZIP resmi UCI 270](https://archive.ics.uci.edu/static/public/270/gas%2Bsensor%2Barray%2Bdrift%2Bdataset%2Bat%2Bdifferent%2Bconcentrations.zip).
2. Ekstrak ZIP yang diunduh. Jika file berada di dalam folder bernama `Dataset`, buka folder tersebut.
3. Ambil sepuluh file batch: `batch1.dat`, `batch2.dat`, `batch3.dat`, `batch4.dat`, `batch5.dat`, `batch6.dat`, `batch7.dat`, `batch8.dat`, `batch9.dat`, dan `batch10.dat`.
4. Salin sepuluh file `.dat` tersebut **langsung ke `datasets/uci270/`**. Jangan ubah nama file dan jangan biarkan semuanya berada di subfolder tambahan.

Struktur akhirnya:

```text
EAS_SPS_PINN/
└── datasets/
    └── uci270/
        ├── README.md
        ├── batch1.dat
        ├── batch2.dat
        ├── batch3.dat
        ├── batch4.dat
        ├── batch5.dat
        ├── batch6.dat
        ├── batch7.dat
        ├── batch8.dat
        ├── batch9.dat
        └── batch10.dat
```

5. Periksa kelengkapan sepuluh file dari PowerShell di root repository:

```powershell
1..10 | ForEach-Object {
    $file = ".\datasets\uci270\batch$_.dat"
    "{0} : {1}" -f $file, (Test-Path $file)
}
```

Semua baris harus menunjukkan `True`. Jika ada `False`, batch tersebut belum ditempatkan dengan benar.

### C. UCI 308: tidak perlu diunduh ulang

Dataset UCI 308 sudah disertakan. Pastikan dua file berikut tersedia:

```text
datasets/
└── uci308/
    ├── rawdata.csv.gz
    └── features.csv
```

Jangan memindahkan atau mengganti nama file tersebut karena runner membaca path repository yang sudah ditentukan.

### D. Setelah file mentah tersedia, jalankan bagian yang diperlukan

Semua perintah dijalankan dari **root repository** menggunakan virtual environment proyek.

| Tujuan | Data mentah tambahan | Perintah |
|---|---|---|
| Dashboard hasil yang sudah tersedia | Tidak perlu raw UCI 322/UCI 270 | `.\.venv\Scripts\python.exe -m streamlit run app.py` |
| Part 1 dari raw data | Dua file UCI 322 | `.\.venv\Scripts\python.exe tools/run_part1.py` |
| Part 2 / P1 | Cache UCI 322 1 Hz sudah disertakan | `.\.venv\Scripts\python.exe tools/run_part2.py` |
| Part 3 / P2 | Cache dan checkpoint P1 sudah disertakan | `.\.venv\Scripts\python.exe tools/run_part3.py` |
| Part 4 / P3 | UCI 308 sudah disertakan | `.\.venv\Scripts\python.exe tools/run_part4.py` |
| Bonus drift | Sepuluh file batch UCI 270 | `.\.venv\Scripts\python.exe tools/run_bonus.py` |

### E. Penting: jangan unggah raw dataset besar ke GitHub

File mentah UCI 322 berukuran ratusan MB per file dan tidak diperlukan untuk menampilkan dashboard atau membaca hasil eksperimen yang sudah disertakan. Untuk menghindari file besar ikut terunggah tanpa sengaja, pola file raw UCI 322 dan UCI 270 dikecualikan melalui `.gitignore`. Simpan file tersebut secara lokal pada path di atas.

Jika ingin membagikan raw dataset kepada anggota lain, arahkan mereka ke halaman resmi UCI dan minta mereka mengunduh sendiri. Jangan mengirim ulang arsip dataset tanpa memeriksa ketentuan sumbernya.

**Ketentuan sumber:** halaman UCI 322 dan UCI 270 menyatakan dataset ditujukan untuk penelitian dan mengecualikan penggunaan komersial. Cantumkan sitasi dataset sesuai informasi pada halaman resmi UCI. UCI 322: [DOI 10.24432/C5WP4C](https://doi.org/10.24432/C5WP4C). UCI 270: [DOI 10.24432/C5MK6M](https://doi.org/10.24432/C5MK6M).

## Hasil utama

Ringkasan berikut mengikuti hasil yang dibahas dalam laporan IEEE terintegrasi. Rincian angka, konfigurasi, tabel, dan visualisasi tersedia di folder `results/` dan `figures/`.

- **Part 1:** implementasi FIR menunjukkan kesesuaian numerik dengan referensi SciPy. Analisis juga mencakup karakteristik frekuensi, turunan, respons transien, dan modulasi aliran.
- **Part 2 / P1:** nilai test R² yang dirangkum dalam laporan adalah 0,589 untuk ethylene–CO dan 0,883 untuk ethylene–methane. Performa tidak seragam pada seluruh kanal sensor.
- **Part 3 / P2:** regularisasi fisika memberikan manfaat pada sebagian kondisi ketika label terbatas, tetapi tidak selalu mengungguli pendekatan data-driven pada setiap konfigurasi.
- **Part 4 / P3:** estimasi konstanta waktu dari tiga sampel UCI 308 menghasilkan median sekitar 2,78 s dengan koefisien variasi antar-sampel rata-rata sekitar 0,118%.
- **Bonus UCI 270:** manfaat decoder fisika berbeda antar-gas. Berdasarkan evaluasi pooled log-RMSE, Ridge lebih baik pada ethanol dan toluene.

Angka di atas merupakan ringkasan hasil eksperimen yang dilaporkan, bukan klaim bahwa model unggul pada seluruh sensor, gas, atau kondisi pengujian. Batasan interpretasinya dijelaskan pada bagian [Catatan metodologis](#catatan-metodologis).

## Struktur repository

```text
EAS_SPS_PINN/
├── app.py                         # Dashboard Streamlit
├── requirements.txt               # Dependensi eksperimen dan aplikasi
├── requirements-dashboard.txt     # Dependensi minimum dashboard
├── README.md                      # Dokumentasi utama repository
├── README_DASHBOARD.md             # Panduan dashboard
├── DATASET_SETUP.md                # Sumber, tata letak, dan ketersediaan dataset
├── SOURCE_CODE_GUIDE.md            # Peta source code
├── MANIFEST_SHA256.csv             # Ukuran dan hash berkas
├── audit/                          # Audit metodologi dan packaging
├── code/
│   ├── core/                       # Modul pemrosesan sinyal dan P1
│   ├── part3/                      # Implementasi dan aset eksperimen P2
│   ├── part4/                      # Implementasi P3
│   ├── bonus/                      # Analisis bonus UCI 270
│   └── build_submission_json.py    # Penyusunan JSON submission
├── datasets/                       # Dataset yang disertakan dan petunjuk raw data
├── processed/                      # Cache preprocessing UCI 322
├── results/                        # JSON, CSV, NPZ, dan checkpoint hasil eksperimen
├── figures/                        # Visualisasi per bagian eksperimen
├── report/                         # Laporan IEEE dalam PDF
├── report_latex/                   # Source LaTeX dan aset laporan
├── presentation/                   # Presentasi proyek dalam PDF
├── tests/                          # Unit test API PINN
└── tools/                           # Runner eksperimen dan validator submission
```

Untuk penjelasan fungsi file Python yang lebih rinci, lihat [`SOURCE_CODE_GUIDE.md`](SOURCE_CODE_GUIDE.md).

## Persiapan lingkungan

Proyek menggunakan Python 3.10 atau lebih baru. Contoh berikut menggunakan **Windows PowerShell** dari direktori root repository.

### 1. Buat virtual environment

```powershell
python -m venv .venv
```

### 2. Pasang seluruh dependensi eksperimen

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika hanya ingin menjalankan dashboard dan tidak melatih ulang model, dependensi minimum dapat dipasang melalui:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

Virtual environment `.venv/` dikecualikan dari Git melalui `.gitignore` dan tidak perlu diunggah ke repository.

## Menjalankan dashboard

Dashboard menggunakan Streamlit untuk menelusuri hasil eksperimen yang sudah tersimpan. Aplikasi membaca berkas JSON, CSV, NPZ, checkpoint, dan gambar dari repository; **membuka dashboard tidak menjalankan ulang proses training PINN**.

Jalankan dari root repository:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit akan menampilkan alamat lokal, umumnya `http://localhost:8501`. Buka alamat tersebut di browser. Jika dashboard tidak terbuka otomatis, salin alamat dari terminal.

Panduan halaman dashboard dan kebutuhan aset tersedia pada [`README_DASHBOARD.md`](README_DASHBOARD.md).

## Menjalankan eksperimen

Semua perintah berikut dijalankan dari **root repository**. Pastikan dependensi pada `requirements.txt` sudah terpasang. Runner dapat memperbarui hasil, tabel, grafik, dan JSON di folder repository.

### Part 1 — Pemrosesan sinyal

Sebelum menjalankan pipeline penuh, unduh dan tempatkan dua file mentah UCI 322 sesuai panduan [Mengunduh dan memasang raw UCI 322](#a-mengunduh-dan-memasang-raw-uci-322-wajib-untuk-mengulang-part-1-dari-data-mentah).

```powershell
.\.venv\Scripts\python.exe tools/run_part1.py
```

Runner mencakup validasi dan preprocessing, interpolasi grid 100 Hz, PSD Welch, FIR anti-aliasing dan desimasi, turunan Savitzky–Golay, analisis respons tangga, serta analisis UCI 308.

### Part 2 — P1: Identifikasi sistem

Menggunakan cache UCI 322 1 Hz yang telah disertakan:

```powershell
.\.venv\Scripts\python.exe tools/run_part2.py
```

Pengaturan default menjalankan 300 epoch, konfigurasi utama dengan window 300 s, ablasi window 600 s, dan seed 2026. Runner menyimpan checkpoint serta memperbarui metrik P1. Opsi seperti `--epochs`, `--window`, `--window2`, dan `--skip-ablation` tersedia untuk pengujian yang disesuaikan.

### Part 3 — P2: Inverse problem

```powershell
.\.venv\Scripts\python.exe tools/run_part3.py
```

Runner menggunakan checkpoint P1 terbaru jika tersedia atau checkpoint beku yang disertakan. Eksperimen penuh mencakup dua dataset, tiga fraksi label, lima nilai lambda, dan tiga seed, sehingga menghasilkan 90 konfigurasi training. Baseline physics-only dan ringkasan antar-seed juga disertakan. Pengaturan default menggunakan 24 epoch.

### Part 4 — P3: PINN waktu-kontinu

```powershell
.\.venv\Scripts\python.exe tools/run_part4.py
```

Pengaturan default menjalankan sampel 3, 35, dan 57 dengan 1.000 langkah, `tau_min = 0.2 s`, dan lambda multiplier 50. Hasil estimasi sensor, konstanta waktu, validasi frekuensi, tabel, dan figur disimpan ke repository.

### Bonus — Analisis drift UCI 270

Untuk menjalankan ulang analisis bonus, unduh dan tempatkan `batch1.dat` sampai `batch10.dat` sesuai panduan [Mengunduh dan memasang raw UCI 270](#b-mengunduh-dan-memasang-raw-uci-270-wajib-hanya-untuk-mengulang-analisis-bonus).

```powershell
.\.venv\Scripts\python.exe tools/run_bonus.py
```

**Catatan:** training ulang, terutama grid P2, membutuhkan waktu komputasi. Untuk melihat hasil yang sudah tersedia tanpa training ulang, jalankan dashboard.

## Pengujian dan validasi

Unit test memeriksa API utama yang berkaitan dengan simulasi MOX, residual fisika diskret, entry point P2, dan penggunaan autograd pada P3.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Validasi berkas submission:

```powershell
.\.venv\Scripts\python.exe tools/validate_submission.py
```

Pemeriksaan validator mencakup struktur empat JSON utama, jumlah kanal dan konfigurasi, keberadaan laporan PDF, batas halaman, referensi gambar LaTeX, deklarasi penggunaan AI, serta aset dashboard. Validator juga memberi peringatan jika file mentah UCI 322 atau UCI 270 belum tersedia; peringatan tersebut berkaitan dengan reproduksi raw-data, bukan kerusakan hasil yang sudah disimpan.

Untuk membangun ulang empat JSON submission dari hasil native yang tersedia:

```powershell
.\.venv\Scripts\python.exe code/build_submission_json.py
```

## Reproduksibilitas dan batasan data

| Pekerjaan | Dapat dijalankan dari repository saat ini? | Keterangan |
|---|---|---|
| Dashboard | Ya | Menggunakan hasil eksperimen, cache, dan gambar yang disertakan. |
| Part 1 penuh | Memerlukan file tambahan | Dua raw text UCI 322 diperlukan untuk mengulang preprocessing dari data 100 Hz. |
| Part 2 / P1 | Ya | Cache UCI 322 1 Hz dan aset eksperimen disertakan. |
| Part 3 / P2 | Ya, dengan aset yang disertakan | Menggunakan cache dan checkpoint P1; training ulang grid penuh memerlukan waktu komputasi. |
| Part 4 / P3 | Ya | Dataset UCI 308 disertakan. |
| Bonus UCI 270 | Memerlukan file tambahan | Sepuluh raw batch UCI 270 diperlukan untuk menjalankan ulang analisis. |

Detail tambahan sumber data dan provenance tersedia pada [`DATASET_SETUP.md`](DATASET_SETUP.md).

## Catatan metodologis

Beberapa batasan penting perlu dipertahankan ketika membaca hasil:

- Lag *cross-correlation* pada Part 1 merupakan lag dinamis efektif, bukan *transport delay* murni.
- Pada Part 2/P1, beberapa kanal sensor ethylene–CO memiliki test R² negatif; performa model tidak seragam di seluruh kanal.
- Pada Part 3/P2, lambda dipilih berdasarkan validation set. Label test tidak digunakan untuk training, *early stopping*, atau pemilihan lambda.
- Part 4/P3 hanya mencakup tiga sampel UCI 308. Nilai R² menunjukkan kecocokan respons sensor, bukan akurasi konsentrasi laten karena ground truth `u(t)` tidak tersedia.
- Analisis bonus UCI 270 bersifat *batch-transductive*, bukan adaptasi online per sampel. Decoder fisika tidak unggul untuk semua gas; ethanol merupakan salah satu kasus yang perlu diperhatikan.
- Modul perkuliahan merujuk pada starter kit, tetapi starter kit tersebut tidak dibagikan kepada kelompok. Implementasi repository mengikuti persamaan, nama komponen, pembagian data, dan skema keluaran yang dinyatakan dalam modul. Kesesuaian signature dengan file starter kit yang tidak tersedia tidak diklaim.

## Dokumentasi dan integritas berkas

Dokumen pendukung:

- [Laporan akhir IEEE (PDF)](report/EAS_SPS_Final_Report_IEEE.pdf)
- [Presentasi proyek (PDF)](presentation/EAS_SPS_PINN_Project_Presentation.pdf)
- [Panduan dashboard](README_DASHBOARD.md)
- [Panduan dataset dan sumber data](DATASET_SETUP.md)
- [Panduan source code](SOURCE_CODE_GUIDE.md)
- [Audit akhir repository dan eksperimen](audit/AUDIT_FINAL.md)
- [Checklist sebelum push](PRE_PUSH_CHECKLIST.md)
- [Laporan pemeriksaan dashboard](DASHBOARD_TEST_REPORT.md)

`MANIFEST_SHA256.csv` menyimpan ukuran dan SHA-256 setiap file repository selain file manifest itu sendiri. Setelah menambahkan atau mengubah file, perbarui manifest dari root repository:

```powershell
.\.venv\Scripts\python.exe tools/update_manifest.py
```

## Lisensi dan penggunaan

Repository ini belum menetapkan lisensi open-source. Karena itu, source code dan materi proyek **tidak otomatis menjadi bebas untuk digunakan ulang atau didistribusikan**. Sebelum repository dijadikan publik, kelompok perlu menyepakati lisensi untuk kode yang dibuat sendiri serta memeriksa ketentuan redistribusi dataset dan materi perkuliahan. Hak dan ketentuan dataset tetap mengikuti sumber aslinya.

---

**Repository:** [github.com/ashasymarc/EAS_SPS_PINN](https://github.com/ashasymarc/EAS_SPS_PINN)  
**Project:** EAS Sistem Pengolahan Sinyal — Kelompok 9  
**Program:** Departemen Teknik Instrumentasi, Fakultas Vokasi, ITS

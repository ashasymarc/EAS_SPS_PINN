# Dataset setup, download instructions, and provenance

Dokumen ini melengkapi bagian **Dataset** di `README.md`. Semua path di bawah dihitung relatif dari root repository `EAS_SPS_PINN_GITHUB`.

## Ringkasan ketersediaan

| Dataset | File mentah yang dibutuhkan | Status di repository |
|---|---|---|
| UCI 322 — Gas Sensor Array Under Dynamic Gas Mixtures | `ethylene_CO.txt`, `ethylene_methane.txt` | Tidak disertakan. Cache 1 Hz ada di `processed/uci322/`. |
| UCI 308 — Gas Sensor Array Under Flow Modulation | `rawdata.csv.gz`, `features.csv` | Sudah disertakan di `datasets/uci308/`. |
| UCI 270 — Gas Sensor Array Drift at Different Concentrations | `batch1.dat` sampai `batch10.dat` | Tidak disertakan. Hasil analisis sudah disertakan. |

## UCI 322: raw data untuk Part 1

- Halaman resmi: https://archive.ics.uci.edu/dataset/322/gas%2Bsensor%2Barray%2Bunder%2Bdynamic%2Bgas%2Bmixtures
- ZIP resmi: https://archive.ics.uci.edu/static/public/322/gas%2Bsensor%2Barray%2Bunder%2Bdynamic%2Bgas%2Bmixtures.zip
- File yang diperlukan: `ethylene_CO.txt` dan `ethylene_methane.txt`.
- Ukuran pada halaman UCI: ZIP sekitar 351,9 MB; file hasil ekstrak sekitar 613,2 MB dan 608,7 MB.
- Tujuan penempatan: `datasets/uci322/`.

Langkah:
1. Unduh ZIP dari halaman UCI atau tautan ZIP resmi.
2. Extract ZIP.
3. Cari dua file dengan nama persis `ethylene_CO.txt` dan `ethylene_methane.txt`.
4. Salin kedua file langsung ke `datasets/uci322/`. Jangan menaruhnya di subfolder tambahan dan jangan mengganti nama.
5. Verifikasi dari root repository:

```powershell
Test-Path .\datasets\uci322\ethylene_CO.txt
Test-Path .\datasets\uci322\ethylene_methane.txt
Get-Item .\datasets\uci322\ethylene_CO.txt, .\datasets\uci322\ethylene_methane.txt |
    Select-Object Name, Length
```

Kedua `Test-Path` harus menghasilkan `True`. File mentah ini diperlukan untuk mengulang pipeline Part 1 dari raw data; dashboard, P1, dan P2 dapat menggunakan hasil/cache yang sudah disertakan.

## UCI 270: raw batches untuk analisis bonus

- Halaman resmi: https://archive.ics.uci.edu/dataset/270/gas%2Bsensor%2Barray%2Bdrift%2Bat%2Bdifferent%2Bconcentrations
- ZIP resmi: https://archive.ics.uci.edu/static/public/270/gas%2Bsensor%2Barray%2Bdrift%2Bdataset%2Bat%2Bdifferent%2Bconcentrations.zip
- File yang diperlukan: `batch1.dat` sampai `batch10.dat`.
- Tujuan penempatan: `datasets/uci270/`.

Langkah:
1. Unduh ZIP dari halaman UCI atau tautan ZIP resmi.
2. Extract ZIP. Jika file berada dalam folder `Dataset`, buka folder tersebut.
3. Salin sepuluh file `batch1.dat` hingga `batch10.dat` langsung ke `datasets/uci270/`.
4. Jangan mengganti nama file atau menaruhnya di subfolder tambahan.
5. Verifikasi dari root repository:

```powershell
1..10 | ForEach-Object {
    $file = ".\datasets\uci270\batch$_.dat"
    "{0} : {1}" -f $file, (Test-Path $file)
}
```

Semua sepuluh file harus menghasilkan `True`. File ini hanya diperlukan untuk mengulang analisis bonus UCI 270; hasil bonus yang sudah disimpan dapat dilihat tanpa mengunduh raw batches.

## UCI 308: file sudah disertakan

Pastikan file berikut ada:
- `datasets/uci308/rawdata.csv.gz`
- `datasets/uci308/features.csv`

Tidak perlu mengunduh ulang untuk menjalankan proyek pada kondisi repository saat ini.

## Struktur folder yang diharapkan

```text
datasets/
├── uci322/
│   ├── README.md
│   ├── ethylene_CO.txt              # unduh sendiri untuk Part 1 raw-to-cache
│   └── ethylene_methane.txt         # unduh sendiri untuk Part 1 raw-to-cache
├── uci308/
│   ├── README.md
│   ├── rawdata.csv.gz               # sudah disertakan
│   └── features.csv                 # sudah disertakan
└── uci270/
    ├── README.md
    ├── batch1.dat                   # unduh sendiri untuk bonus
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

## Menjalankan pipeline terkait

Dari root repository, setelah file yang diperlukan ditempatkan:

```powershell
# Part 1: membutuhkan dua raw text UCI 322
.\.venv\Scripts\python.exe tools/run_part1.py

# Bonus: membutuhkan batch1.dat sampai batch10.dat UCI 270
.\.venv\Scripts\python.exe tools/run_bonus.py
```

Dashboard tidak membutuhkan raw UCI 322 atau raw UCI 270. Dashboard membaca hasil, cache, dan visualisasi yang sudah disertakan.

## Mengapa raw data tidak di-commit ke GitHub?

Dua file mentah UCI 322 berukuran lebih dari 600 MB masing-masing setelah diekstrak, sehingga tidak sesuai untuk GitHub biasa dan tidak diperlukan untuk melihat hasil yang telah dipaketkan. File raw UCI 270 juga disimpan sebagai unduhan lokal agar repository tetap ringkas. `.gitignore` mengecualikan file raw tersebut.

Jangan menghapus cache UCI 322 di `processed/uci322/` jika ingin menjalankan P1/P2 tanpa mengunduh ulang file mentah.

## Ketentuan dan sitasi

Halaman dataset UCI 322 dan UCI 270 menyebutkan penggunaan untuk penelitian dan mengecualikan penggunaan komersial. Periksa ketentuan terkini pada halaman sumber sebelum penggunaan atau redistribusi.

1. Fonollosa, J. (2015). *Gas sensor array under dynamic gas mixtures* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5WP4C
2. Vergara, A. (2012). *Gas Sensor Array Drift at Different Concentrations* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MK6M
3. UCI Machine Learning Repository. *Gas Sensor Array Under Flow Modulation*. https://doi.org/10.24432/C5BG7G

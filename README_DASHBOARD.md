# EAS SPS PINN — Interactive Dashboard

Dashboard berbasis Streamlit untuk mengeksplorasi hasil eksperimen yang sudah tersimpan.

## Halaman dashboard

1. Project Overview
2. Part 1 — Signal Processing
3. Part 2 — System Identification
4. Part 3 — Inverse Problem PINN
5. Part 4 — Continuous-Time PINN
6. Bonus — UCI 270 Sensor Drift

Dashboard membaca JSON, CSV, NPZ, dan gambar dari folder `results/`, `processed/`, dan `figures/`. Aplikasi tidak menjalankan ulang training PINN ketika dibuka.

## Instalasi dan menjalankan (Windows PowerShell)

Dari root repository:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

Jika browser tidak terbuka otomatis, buka `http://localhost:8501` atau alamat yang dicetak di terminal.

## File yang dibutuhkan

- `app.py`
- `requirements-dashboard.txt`
- `results/`
- `figures/`
- `processed/uci322/`

Jangan memindahkan `app.py` keluar dari root repository. Path data dan hasil dibaca relatif terhadap root tersebut.

## Dataset mentah

Raw UCI 322 dan UCI 270 tidak dibutuhkan hanya untuk membuka dashboard. Dashboard menggunakan cache dan hasil eksperimen yang telah disimpan. UCI 308 raw data tetap disertakan untuk dokumentasi dan reproduksi Part 1.6/Part 4.

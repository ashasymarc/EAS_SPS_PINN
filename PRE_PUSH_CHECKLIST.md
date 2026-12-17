# Pre-push checklist — EAS SPS PINN

Repository ini sudah dipaketkan mengikuti berkas dan hasil proyek yang tersedia. Sebelum push final:

## Wajib dilakukan oleh kelompok

- [ ] Ganti `presentation/EAS_SPS_PINN_Project_Presentation.pdf` dengan PDF presentasi revisi. Gunakan nama file dan lokasi yang sama agar tautan README tetap benar.
- [ ] Pastikan presentasi berdurasi 10 menit dan seluruh anggota siap menjawab tanya jawab 5 menit.
- [ ] Pastikan setiap anggota memahami kode, pembagian data, metrik, keterbatasan, dan hasil yang akan dipresentasikan.
- [ ] Pastikan seluruh anggota menyetujui publikasi nama dan NRP pada laporan jika repository akan dibuat public.
- [ ] Tentukan apakah repository akan private atau public. Jika public, sepakati lisensi kode dan periksa izin redistribusi dataset UCI 308.

## Setelah mengganti presentasi

Jalankan dari root repository:

```powershell
python tools/update_manifest.py
python -m unittest discover -s tests -v
python tools/validate_submission.py
```

Pastikan semua pemeriksaan lulus. Validator akan memberi peringatan bahwa raw UCI 322 dan UCI 270 tidak disertakan; status tersebut sudah didokumentasikan dan tidak menghapus hasil eksperimen yang tersedia.

## Push ke GitHub

```powershell
git status
git add .
git status
git commit -m "Final EAS SPS PINN project"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

Ganti URL remote dengan repository kelompok. Jika remote sudah ditambahkan, jangan jalankan `git remote add origin` lagi.

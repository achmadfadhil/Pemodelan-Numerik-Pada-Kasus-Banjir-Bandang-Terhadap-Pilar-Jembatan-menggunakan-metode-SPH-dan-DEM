# Simulasi Banjir Bandang terhadap Pilar Jembatan dengan DEM–SPH

Proyek Research-Based Learning (RBL) untuk mata kuliah FI3172 Komputasi Granular dan Sistem Fisis, Institut Teknologi Bandung.

Proyek ini memodelkan aliran banjir bandang yang membawa batuan menuju pilar jembatan. Aliran air dimodelkan dengan Smoothed Particle Hydrodynamics (SPH), sementara gerak dan tumbukan batuan dimodelkan dengan Discrete Element Method (DEM). Simulasi digunakan untuk mengamati interaksi air dan batuan serta respons pilar.

## Isi repositori

- [`SIMULASI_BANJIR_BANDANG_SPH_DEM.py`](SIMULASI_BANJIR_BANDANG_SPH_DEM.py) — skrip utama simulasi.
- [`Hasil_Simulasi/`](Hasil_Simulasi/) — visualisasi dan keluaran simulasi yang sudah diunggah.

## Animasi simulasi
![Animasi simulasi banjir bandang](Hasil_Simulasi/JUMLAH_BATUAN_12/animasi_simulasi.gif)
![Animasi simulasi banjir bandang](Hasil_Simulasi/pilar_terguling/20261201_223715_081651/animasi_simulasi.gif)
## Cara menjalankan

Buka terminal di folder utama proyek, lalu jalankan:

```bash
python SIMULASI_BANJIR_BANDANG_SPH_DEM.py
```



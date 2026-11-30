# Studi Kasus & Benchmark Algoritma TSP — Rute Pengantaran Kurir Kota Surakarta (Solo)

Proyek ini membandingkan tiga algoritma penyelesaian **Traveling Salesperson Problem (TSP)** pada studi kasus rute pengantaran paket kurir untuk 8 lokasi nyata di Kota Surakarta serta pengujian skalabilitas pada titik acak 2D (jarak Euclidean).

## Struktur Proyek

```text
DAA PROJECT/
├── main.py                  # Entry point utama (studi kasus + benchmark + grafik)
├── requirements.txt         # Daftar dependensi Python (numpy, pandas, matplotlib)
├── src/
│   ├── __init__.py
│   ├── data_surakarta.py    # Daftar 8 lokasi Surakarta & matriks jarak 2D manual (km)
│   ├── utils.py             # Validasi rute, hitung jarak, dan generator titik acak 2D
│   ├── brute_force.py       # Brute Force / Exhaustive Search O(N!), khusus N <= 9
│   ├── held_karp.py         # Dynamic Programming (Held-Karp) bitmasking O(N^2 * 2^N)
│   ├── nearest_neighbor.py  # Greedy Nearest Neighbor O(N^2)
│   └── benchmark.py         # Pengukuran waktu perf_counter, tabel DataFrame, & grafik
├── tests/
│   └── test_tsp.py          # Unit test validasi akurasi dan batas N
├── results/                 # Output CSV hasil benchmark skalabilitas
└── figures/                 # Output grafik perbandingan waktu eksekusi (skala log)
```

## Cara Menjalankan

1. Aktifkan virtual environment atau pastikan dependensi terpasang:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan program utama:
   ```bash
   python main.py
   ```
   Untuk menampilkan jendela grafik secara interaktif:
   ```bash
   python main.py --show-plot
   ```
3. Jalankan unit test:
   ```bash
   python -m unittest discover -s tests -v
   ```

## Mengubah Matriks Jarak Surakarta

Buka file `src/data_surakarta.py` dan ubah langsung nilai pada variabel `SURAKARTA_DISTANCE_MATRIX` (dalam satuan kilometer).

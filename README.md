# Studi Kasus & Benchmark Algoritma TSP — Rute Pengantaran Kurir Kota Surakarta (Solo)

Proyek ini membandingkan algoritma penyelesaian **Traveling Salesperson Problem (TSP)** pada studi kasus rute pengantaran paket kurir di Kota Surakarta (matriks jarak manual 8 titik & koordinat GPS Haversine 16 titik) serta pengujian skalabilitas waktu (`time.perf_counter`) dan memori (`tracemalloc`).

## Struktur Proyek

```text
DAA PROJECT/
├── main.py                  # Entry point utama (studi kasus + Haversine + benchmark + grafik)
├── requirements.txt         # Daftar dependensi Python (numpy, pandas, matplotlib)
├── src/
│   ├── __init__.py
│   ├── data_surakarta.py    # 8 lokasi matriks manual & 16 titik GPS Surakarta (Haversine)
│   ├── utils.py             # Validasi rute, Euclidean, Haversine, generator seragam & clustered
│   ├── brute_force.py       # Brute Force / Exhaustive Search O(N!), khusus N <= 9
│   ├── held_karp.py         # Dynamic Programming (Held-Karp) bitmasking O(N^2 * 2^N)
│   ├── nearest_neighbor.py  # Greedy Nearest Neighbor O(N^2)
│   ├── two_opt.py           # Perbaikan lokal 2-opt (delta cost + jumlah iterasi)
│   └── benchmark.py         # Pengukuran waktu, tracemalloc, eksperimen E1-E4, & grafik
├── tests/
│   └── test_tsp.py          # Unit test validasi akurasi, 2-opt, Haversine, & batas N
├── results/                 # Output CSV hasil benchmark & eksperimen
└── figures/                 # Output grafik waktu (log), memori (log), & gap kualitas
```

## Cara Menjalankan

1. Pastikan dependensi terpasang:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan studi kasus & benchmark utama:
   ```bash
   python main.py
   ```
   Opsi tambahan:
   - `python main.py --full-article` : menjalankan juga eksperimen multi-seed **E1** (hingga $N=18$), **E2** (hingga batas Held-Karp $N=20$), dan skala besar **E3** ($N = 50 \dots 500$).
   - `python main.py --show-plot` : menampilkan jendela grafik `matplotlib` secara interaktif.
3. Jalankan unit test:
   ```bash
   python -m unittest discover -s tests -v
   ```

## Mengubah Data Nyata Surakarta

- **Matriks manual (8 lokasi):** ubah `SURAKARTA_LOCATIONS` dan `SURAKARTA_DISTANCE_MATRIX` di `src/data_surakarta.py`.
- **Koordinat GPS (Haversine 16 lokasi):** ubah atau tambah daftar `(Nama, (Latitude, Longitude))` pada `SURAKARTA_HAVERSINE_POINTS` di `src/data_surakarta.py`.

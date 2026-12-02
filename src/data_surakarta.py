"""
Data lokasi pengantaran paket kurir dan matriks jarak manual di Kota Surakarta (Solo).

Pengguna dapat mengubah atau menimpa angka pada SURAKARTA_DISTANCE_MATRIX secara langsung
untuk menyesuaikan jarak rute riil (dalam satuan kilometer).
"""

from typing import Dict, List, Tuple
import numpy as np

from .utils import compute_haversine_matrix


# ==============================================================================
# 1. DAFTAR 8 LOKASI PENGANTARAN NYATA DI KOTA SURAKARTA (SOLO)
# ==============================================================================
SURAKARTA_LOCATIONS: List[str] = [
    "SPX Express Jebres 2 Hub",  # Index 0 (Depot / Start-Finish)
    "Kampus UNS Kentingan",      # Index 1
    "Stasiun Solo Balapan",      # Index 2
    "Pasar Gede Solo",           # Index 3
    "Solo Paragon Mall",         # Index 4
    "Kampung Batik Kauman",      # Index 5
    "Alun-Alun Utara Keraton",   # Index 6
    "Solo Grand Mall",           # Index 7
]


# ==============================================================================
# 2. MATRIKS JARAK 2D MANUAL (SATUAN: KILOMETER / KM)
#    Baris i -> Kolom j menyatakan jarak dari lokasi i ke lokasi j.
#    Silakan ubah/timpa angka di bawah ini sesuai pengukuran jarak Anda.
# ==============================================================================
SURAKARTA_DISTANCE_MATRIX: List[List[float]] = [
    #  0     1     2     3     4     5     6     7
    [0.0,  2.6,  2.0,  1.0,  3.6,  2.0,  1.7,  4.1],  # 0: SPX Express Jebres 2 Hub 
    [2.6,  0.0,  4.2,  3.6,  6.0,  4.6,  4.3,  6.7],  # 1: Kampus UNS Kentingan
    [2.0,  4.2,  0.0,  2.5,  2.0,  2.8,  2.8,  2.8],  # 2: Stasiun Solo Balapan
    [1.0,  3.6,  2.5,  0.0,  3.1,  1.0,  0.6,  3.1],  # 3: Pasar Gede Solo
    [3.6,  6.0,  2.0,  3.1,  0.0,  2.6,  2.8,  0.7],  # 4: Solo Paragon Mall
    [2.0,  4.6,  2.8,  1.0,  2.6,  0.0,  0.7,  2.5],  # 5: Kampung Batik Kauman
    [1.7,  4.3,  2.8,  0.6,  2.8,  0.7,  0.0,  3.5],  # 6: Alun-Alun Utara Keraton
    [4.1,  6.7,  2.8,  3.1,  0.7,  2.5,  3.5,  0.0],  # 7: Solo Grand Mall
]


def validate_distance_matrix(matrix: np.ndarray) -> None:
    """Memvalidasi bahwa matriks jarak berbentuk persegi N x N dan bernilai non-negatif."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"Matriks jarak harus berbentuk persegi (N x N), ditemukan shape {matrix.shape}."
        )
    if matrix.shape[0] < 2:
        raise ValueError("Jumlah lokasi minimal adalah 2 titik.")
    if np.any(matrix < 0):
        raise ValueError("Matriks jarak tidak boleh mengandung nilai negatif.")


def get_surakarta_data() -> Tuple[List[str], np.ndarray]:
    """
    Mengembalikan daftar nama lokasi Surakarta dan salinan matriks jarak sebagai numpy.ndarray.
    """
    dist_array = np.array(SURAKARTA_DISTANCE_MATRIX, dtype=np.float64)
    validate_distance_matrix(dist_array)
    if len(SURAKARTA_LOCATIONS) != dist_array.shape[0]:
        raise ValueError(
            "Jumlah lokasi tidak cocok dengan dimensi SURAKARTA_DISTANCE_MATRIX."
        )
    return list(SURAKARTA_LOCATIONS), dist_array


# ==============================================================================
# 3. DATA KASUS NYATA SKALA MENENGAH: 16 TITIK KOORDINAT GPS (HAVERSINE)
#    Mengacu pada Eksperimen E4 (15-20 titik nyata dengan jarak Haversine).
#    Format setiap item: (Nama Lokasi, (Latitude, Longitude)) dalam derajat.
# ==============================================================================
SURAKARTA_HAVERSINE_POINTS: List[Tuple[str, Tuple[float, float]]] = [
    ("SPX Express Jebres 2 Hub", (-7.5618, 110.8363)), # Index 0 (Depot)
    ("Kampus UNS Kentingan", (-7.5594, 110.8563)),     # Index 1
    ("Stasiun Solo Balapan", (-7.5566, 110.8214)),     # Index 2
    ("Pasar Gede Solo", (-7.5696, 110.8316)),          # Index 3
    ("Solo Paragon Mall", (-7.5622, 110.8100)),        # Index 4
    ("Kampung Batik Kauman", (-7.5731, 110.8263)),     # Index 5
    ("Alun-Alun Utara Keraton", (-7.5740, 110.8296)),  # Index 6
    ("Solo Grand Mall", (-7.5665, 110.8075)),          # Index 7
    ("Stasiun Purwosari", (-7.5615, 110.7965)),        # Index 8
    ("Terminal Tirtonadi", (-7.5512, 110.8185)),       # Index 9
    ("Stadion Manahan", (-7.5554, 110.8065)),          # Index 10
    ("Pura Mangkunegaran", (-7.5666, 110.8229)),       # Index 11
    ("Taman Balekambang", (-7.5533, 110.8099)),        # Index 12
    ("RSUD Dr. Moewardi", (-7.5585, 110.8419)),        # Index 13
    ("Pasar Klewer", (-7.5752, 110.8267)),             # Index 14
    ("Taman Sriwedari", (-7.5683, 110.8130)),          # Index 15
]


def get_surakarta_haversine_data() -> Tuple[List[str], np.ndarray, np.ndarray]:
    """
    Mengembalikan (nama_lokasi, matriks_jarak_haversine_km, array_koordinat)
    untuk 16 titik pengantaran nyata di Kota Surakarta.
    """
    names = [item[0] for item in SURAKARTA_HAVERSINE_POINTS]
    coords = np.array([item[1] for item in SURAKARTA_HAVERSINE_POINTS], dtype=np.float64)
    dist_matrix = compute_haversine_matrix(coords)
    validate_distance_matrix(dist_matrix)
    return names, dist_matrix, coords

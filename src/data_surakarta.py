"""
Data lokasi pengantaran paket kurir dan matriks jarak manual di Kota Surakarta (Solo).

Pengguna dapat mengubah atau menimpa angka pada SURAKARTA_DISTANCE_MATRIX secara langsung
untuk menyesuaikan jarak rute riil (dalam satuan kilometer).
"""

from typing import List, Tuple
import numpy as np


# ==============================================================================
# 1. DAFTAR 8 LOKASI PENGANTARAN NYATA DI KOTA SURAKARTA (SOLO)
# ==============================================================================
SURAKARTA_LOCATIONS: List[str] = [
    "Hub Expedisi Jebres",       # Index 0 (Depot / Start-Finish)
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
    [0.0,  1.6,  3.5,  2.8,  4.9,  3.6,  3.9,  5.5],  # 0: Hub Expedisi Jebres
    [1.6,  0.0,  4.8,  4.0,  6.1,  4.8,  5.1,  6.7],  # 1: Kampus UNS Kentingan
    [3.5,  4.8,  0.0,  2.1,  2.0,  2.8,  3.1,  2.8],  # 2: Stasiun Solo Balapan
    [2.8,  4.0,  2.1,  0.0,  2.9,  1.1,  1.3,  3.6],  # 3: Pasar Gede Solo
    [4.9,  6.1,  2.0,  2.9,  0.0,  2.4,  2.7,  1.3],  # 4: Solo Paragon Mall
    [3.6,  4.8,  2.8,  1.1,  2.4,  0.0,  0.7,  2.6],  # 5: Kampung Batik Kauman
    [3.9,  5.1,  3.1,  1.3,  2.7,  0.7,  0.0,  2.9],  # 6: Alun-Alun Utara Keraton
    [5.5,  6.7,  2.8,  3.6,  1.3,  2.6,  2.9,  0.0],  # 7: Solo Grand Mall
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

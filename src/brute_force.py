"""
Implementasi algoritma Brute Force (Exhaustive Search) untuk Traveling Salesperson Problem (TSP).

Kompleksitas Waktu : O(N!)  (tepatnya (N - 1)! permutasi dengan titik awal tetap)
Kompleksitas Memori: O(N)
Catatan            : Dibatasi khusus untuk N <= 9 agar waktu eksekusi tetap terkendali.
"""

from itertools import permutations
from typing import List, Tuple
import numpy as np

from .utils import tour_length


def solve_tsp_brute_force(
    dist_matrix: np.ndarray,
    start: int = 0,
    max_n: int = 9,
) -> Tuple[List[int], float]:
    """
    Menyelesaikan TSP secara eksak dengan memeriksa seluruh permutasi rute yang mungkin.

    Parameter:
        dist_matrix : Matriks jarak 2D berukuran N x N.
        start       : Indeks kota awal dan akhir (default: 0).
        max_n       : Batas maksimum jumlah kota (default: 9).

    Mengembalikan:
        (best_route, best_distance) dengan best_route diawali dan diakhiri indeks `start`.
    """
    n = dist_matrix.shape[0]
    if n > max_n:
        raise ValueError(
            f"Brute Force dibatasi untuk N <= {max_n} (diterima N={n}) karena kompleksitas O(N!)."
        )
    if n <= 1:
        return [start, start] if n == 1 else [], 0.0

    other_cities = [city for city in range(n) if city != start]
    best_distance = float("inf")
    best_route: List[int] = []

    # Cek seluruh (N - 1)! permutasi urutan kunjungan kota selain depot awal
    for perm in permutations(other_cities):
        candidate_route = [start, *perm, start]
        candidate_dist = tour_length(candidate_route, dist_matrix)
        if candidate_dist < best_distance:
            best_distance = candidate_dist
            best_route = candidate_route

    return best_route, float(best_distance)

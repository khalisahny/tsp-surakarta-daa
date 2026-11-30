"""
Implementasi algoritma Greedy (Nearest Neighbor) untuk Traveling Salesperson Problem (TSP).

Pada setiap langkah, kurir memilih lokasi terdekat yang belum dikunjungi dari posisi saat ini.

Kompleksitas Waktu : O(N^2)
Kompleksitas Memori: O(N)
"""

from typing import List, Tuple
import numpy as np

from .utils import tour_length


def solve_tsp_nearest_neighbor(
    dist_matrix: np.ndarray,
    start: int = 0,
) -> Tuple[List[int], float]:
    """
    Menyelesaikan TSP menggunakan heuristik Greedy Nearest Neighbor dari titik awal `start`.

    Parameter:
        dist_matrix : Matriks jarak 2D berukuran N x N.
        start       : Indeks kota awal dan akhir (default: 0).

    Mengembalikan:
        (route, total_distance) dengan `route` diawali dan diakhiri indeks `start`.
    """
    n = dist_matrix.shape[0]
    if n <= 1:
        return [start, start] if n == 1 else [], 0.0

    visited = [False] * n
    visited[start] = True
    route: List[int] = [start]
    current = start

    # Ulangi sebanyak N - 1 kali untuk memilih tetangga terdekat berikutnya
    for _ in range(n - 1):
        nearest_city = -1
        nearest_dist = float("inf")
        row = dist_matrix[current]

        for candidate in range(n):
            if not visited[candidate] and float(row[candidate]) < nearest_dist:
                nearest_dist = float(row[candidate])
                nearest_city = candidate

        visited[nearest_city] = True
        route.append(nearest_city)
        current = nearest_city

    # Kembali ke depot awal
    route.append(start)
    total_distance = tour_length(route, dist_matrix)
    return route, float(total_distance)

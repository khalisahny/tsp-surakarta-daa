"""
Implementasi algoritma perbaikan lokal 2-opt untuk Traveling Salesperson Problem (TSP).

Menghitung perubahan (delta) biaya secara langsung tanpa menghitung ulang seluruh tur
untuk matriks jarak simetris, serta mendukung matriks asimetris secara aman.
"""

from typing import List, Sequence, Tuple
import numpy as np

from .nearest_neighbor import solve_tsp_nearest_neighbor
from .utils import tour_length


def _segment_reversal_delta(
    route: List[int],
    dist: List[List[float]],
    i: int,
    k: int,
    is_symmetric: bool,
) -> float:
    """
    Menghitung selisih biaya (new_cost - old_cost) jika segmen route[i : k + 1] dibalik.
    Nilai negatif berarti perbaikan (rute menjadi lebih pendek).
    """
    a, b = route[i - 1], route[i]
    c, d = route[k], route[k + 1]

    if is_symmetric:
        return (dist[a][c] + dist[b][d]) - (dist[a][b] + dist[c][d])

    # Untuk matriks asimetris (jalan satu arah), hitung perubahan sisi luar dan arah segmen dalam
    old_cost = dist[a][b] + dist[c][d]
    new_cost = dist[a][c] + dist[b][d]
    for idx in range(i, k):
        u, v = route[idx], route[idx + 1]
        old_cost += dist[u][v]
        new_cost += dist[v][u]
    return new_cost - old_cost


def solve_tsp_two_opt_with_stats(
    initial_route: Sequence[int],
    dist_matrix: np.ndarray,
    eps: float = 1e-9,
) -> Tuple[List[int], float, int]:
    """
    Memperbaiki rute awal menggunakan pencarian lokal 2-opt (first/best improvement per pass)
    hingga tidak ditemukan perbaikan lagi.

    Mengembalikan:
        (best_route, best_distance, improvement_iterations)
    """
    route = list(initial_route)
    n = len(route) - 1
    if n <= 3:
        return route, tour_length(route, dist_matrix), 0

    is_symmetric = bool(np.allclose(dist_matrix, dist_matrix.T, rtol=1e-9, atol=1e-12))
    dist_list: List[List[float]] = dist_matrix.tolist()

    iterations = 0
    improved = True

    while improved:
        improved = False
        best_delta = -eps
        best_i = -1
        best_k = -1

        for i in range(1, n - 1):
            for k in range(i + 1, n):
                delta = _segment_reversal_delta(route, dist_list, i, k, is_symmetric)
                if delta < best_delta:
                    best_delta = delta
                    best_i = i
                    best_k = k

        if best_i != -1:
            route[best_i : best_k + 1] = reversed(route[best_i : best_k + 1])
            iterations += 1
            improved = True

    total_distance = tour_length(route, dist_matrix)
    return route, float(total_distance), iterations


def solve_tsp_nn_two_opt_with_stats(
    dist_matrix: np.ndarray,
    start: int = 0,
) -> Tuple[List[int], float, int]:
    """
    Menjalankan Greedy Nearest Neighbor sebagai rute awal lalu menyempurnakannya dengan 2-opt.
    Mengembalikan (route, total_distance, two_opt_iterations).
    """
    nn_route, _ = solve_tsp_nearest_neighbor(dist_matrix, start=start)
    return solve_tsp_two_opt_with_stats(nn_route, dist_matrix)


def solve_tsp_nn_two_opt(
    dist_matrix: np.ndarray,
    start: int = 0,
) -> Tuple[List[int], float]:
    """
    Wrapper standar untuk NN + 2-opt yang mengembalikan (route, total_distance).
    """
    route, total_distance, _ = solve_tsp_nn_two_opt_with_stats(dist_matrix, start=start)
    return route, total_distance

"""
Implementasi algoritma Dynamic Programming (Held-Karp) untuk Traveling Salesperson Problem (TSP).

Menggunakan bitmasking dan tabel memoisasi berbasis NumPy untuk menyimpan subproblem optimal:
    dp[mask, j] = jarak minimum mengunjungi himpunan kota pada `mask` dan berakhir di kota `j`.

Kompleksitas Waktu : O(N^2 * 2^N)
Kompleksitas Memori: O(N * 2^N)
"""

from typing import List, Tuple
import numpy as np


def _masks_by_popcount(m: int) -> List[np.ndarray]:
    """
    Mengelompokkan seluruh bitmask 0..(2^m - 1) berdasarkan jumlah bit aktif (popcount).
    Mengembalikan list di mana indeks k berisi array mask dengan tepat k bit aktif.
    """
    all_masks = np.arange(1 << m, dtype=np.int32)
    popcounts = np.zeros(1 << m, dtype=np.int32)
    for bit in range(m):
        popcounts += (all_masks >> bit) & 1
    return [all_masks[popcounts == k] for k in range(m + 1)]


def solve_tsp_held_karp(
    dist_matrix: np.ndarray,
    start: int = 0,
) -> Tuple[List[int], float]:
    """
    Menyelesaikan TSP secara eksak (optimal global) menggunakan algoritma Held-Karp
    dengan bitmasking dan tabel DP berbasis NumPy.

    Parameter:
        dist_matrix : Matriks jarak 2D berukuran N x N.
        start       : Indeks kota awal dan akhir (default: 0).

    Mengembalikan:
        (best_route, best_distance) dengan best_route diawali dan diakhiri indeks `start`.
    """
    n = dist_matrix.shape[0]
    if n <= 1:
        return [start, start] if n == 1 else [], 0.0

    # Petakan N - 1 kota selain `start` ke indeks bit 0 .. (n - 2)
    other_nodes = [i for i in range(n) if i != start]
    m = len(other_nodes)
    full_mask = (1 << m) - 1

    idx_arr = np.array(other_nodes, dtype=np.int32)
    dist_from_start = dist_matrix[start, idx_arr].astype(np.float64)
    dist_to_start = dist_matrix[idx_arr, start].astype(np.float64)
    sub_dist = dist_matrix[np.ix_(idx_arr, idx_arr)].astype(np.float64)

    # Tabel memoisasi NumPy berukuran (2^(N-1), N-1) agar hemat memori
    # dp[mask, last] menyimpan biaya minimum mengunjungi himpunan `mask` dan berakhir di `last`
    dp = np.full((1 << m, m), np.inf, dtype=np.float64)
    parent = np.full((1 << m, m), -1, dtype=np.int32)

    # Basis DP (ukuran himpunan = 1): rute langsung dari `start` ke kota `i`
    for i in range(m):
        dp[1 << i, i] = dist_from_start[i]

    # Kelompokkan mask berdasarkan jumlah kota yang telah dikunjungi (k = 2 .. m)
    masks_by_k = _masks_by_popcount(m)

    for k in range(2, m + 1):
        masks_k = masks_by_k[k]
        for last in range(m):
            bit_last = 1 << last
            sub_masks = masks_k[(masks_k & bit_last) != 0]
            if sub_masks.size == 0:
                continue

            prev_masks = sub_masks ^ bit_last
            # Hitung seluruh kandidat biaya dari `prev` -> `last` secara vektorisasi NumPy
            candidates = dp[prev_masks] + sub_dist[:, last]
            best_prev = np.argmin(candidates, axis=1)
            row_idx = np.arange(sub_masks.size)

            dp[sub_masks, last] = candidates[row_idx, best_prev]
            parent[sub_masks, last] = best_prev

    # Tutup tur dengan kembali ke kota `start`
    final_candidates = dp[full_mask] + dist_to_start
    best_last = int(np.argmin(final_candidates))
    best_total = float(final_candidates[best_last])

    # Rekonstruksi rute optimal secara mundur dari `best_last` menuju `start`
    reversed_order: List[int] = []
    curr_mask = full_mask
    curr_idx = best_last
    while curr_idx != -1:
        reversed_order.append(other_nodes[curr_idx])
        prev_idx = int(parent[curr_mask, curr_idx])
        curr_mask ^= 1 << curr_idx
        curr_idx = prev_idx

    best_route = [start, *reversed(reversed_order), start]
    return best_route, best_total

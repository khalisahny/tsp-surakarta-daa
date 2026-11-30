"""
Implementasi algoritma Dynamic Programming (Held-Karp) untuk Traveling Salesperson Problem (TSP).

Menggunakan bitmasking dan tabel memoisasi berbasis NumPy untuk menyimpan subproblem optimal:
    dp[mask, j] = jarak minimum mengunjungi himpunan kota pada `mask` dan berakhir di kota `j`.

Kompleksitas Waktu : O(N^2 * 2^N)
Kompleksitas Memori: O(N * 2^N)
"""

from typing import List, Tuple
import numpy as np


def solve_tsp_held_karp(
    dist_matrix: np.ndarray,
    start: int = 0,
) -> Tuple[List[int], float]:
    """
    Menyelesaikan TSP secara eksak (optimal global) menggunakan algoritma Held-Karp
    dengan bitmasking dan memoisasi top-down / tabel NumPy.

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

    # Matriks jarak lokal antara `start` dan `other_nodes`, serta antar `other_nodes`
    dist_from_start = [float(dist_matrix[start, node]) for node in other_nodes]
    dist_to_start = [float(dist_matrix[node, start]) for node in other_nodes]
    sub_dist = [
        [float(dist_matrix[other_nodes[u], other_nodes[v]]) for v in range(m)]
        for u in range(m)
    ]

    # Tabel memoisasi NumPy berukuran (2^(N-1), N-1) agar hemat memori
    # dp[mask, last] menyimpan biaya minimum untuk mengunjungi himpunan `mask` dan berakhir di `last`
    dp = np.full((1 << m, m), np.inf, dtype=np.float64)
    parent = np.full((1 << m, m), -1, dtype=np.int32)

    # Basis DP: rute langsung dari `start` ke masing-masing kota `i`
    for i in range(m):
        dp[1 << i, i] = dist_from_start[i]

    # Precompute daftar subset berdasarkan ukuran (popcount) atau iterasi mask bertingkat
    # Iterasi dari mask kecil ke besar menjamin seluruh subproblem yang dibutuhkan sudah termemoisasi
    for mask in range(1, 1 << m):
        # Ambil semua bit aktif dalam mask saat ini
        active_bits = [u for u in range(m) if (mask & (1 << u))]
        if len(active_bits) < 2:
            continue

        for last in active_bits:
            prev_mask = mask ^ (1 << last)
            prev_row = dp[prev_mask]

            best_val = float("inf")
            best_prev = -1
            col_dist = sub_dist

            for prev in active_bits:
                if prev == last:
                    continue
                cand = float(prev_row[prev]) + col_dist[prev][last]
                if cand < best_val:
                    best_val = cand
                    best_prev = prev

            dp[mask, last] = best_val
            parent[mask, last] = best_prev

    # Tutup tur dengan kembali ke kota `start`
    best_total = float("inf")
    best_last = -1
    final_row = dp[full_mask]
    for last in range(m):
        cand = float(final_row[last]) + dist_to_start[last]
        if cand < best_total:
            best_total = cand
            best_last = last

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
    return best_route, float(best_total)

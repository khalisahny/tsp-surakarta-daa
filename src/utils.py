"""
Utilitas umum untuk validasi rute, perhitungan jarak, pemformatan rute, dan pembangkit data sintetis.
"""

from typing import List, Sequence
import numpy as np


def tour_length(tour: Sequence[int], dist_matrix: np.ndarray) -> float:
    """
    Menghitung total jarak rute tertutup (tour) berdasarkan matriks jarak.
    Format tour harus diawali dan diakhiri oleh kota yang sama, misalnya [0, 1, 2, 0].
    """
    if len(tour) < 2:
        return 0.0
    total = 0.0
    for i in range(len(tour) - 1):
        total += float(dist_matrix[tour[i], tour[i + 1]])
    return total


def is_valid_tour(tour: Sequence[int], n: int, start: int = 0) -> bool:
    """
    Memvalidasi bahwa rute mengunjungi tepat seluruh N kota sekali dan kembali ke kota awal.
    """
    if len(tour) != n + 1:
        return False
    if tour[0] != start or tour[-1] != start:
        return False
    visited = tour[:-1]
    return len(set(visited)) == n and set(visited) == set(range(n))


def format_route_names(tour: Sequence[int], locations: Sequence[str]) -> str:
    """Mengubah daftar indeks rute menjadi string nama lokasi yang terhubung dengan panah."""
    return " -> ".join(locations[idx] for idx in tour)


def generate_random_points(n: int, seed: int = 42, scale: float = 100.0) -> np.ndarray:
    """
    Membangkitkan N titik koordinat acak 2D secara seragam pada rentang [0, scale).
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, scale, size=(n, 2))


def compute_euclidean_matrix(points: np.ndarray) -> np.ndarray:
    """
    Menghitung matriks jarak Euclidean 2D simetris berukuran N x N dari array koordinat (N, 2).
    """
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))

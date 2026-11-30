"""
Unit test untuk memvalidasi kebenaran implementasi Brute Force, Held-Karp DP,
Greedy Nearest Neighbor, serta validitas data Kota Surakarta.
"""

import unittest
import numpy as np

from src.brute_force import solve_tsp_brute_force
from src.data_surakarta import get_surakarta_data
from src.held_karp import solve_tsp_held_karp
from src.nearest_neighbor import solve_tsp_nearest_neighbor
from src.utils import compute_euclidean_matrix, generate_random_points, is_valid_tour


class TestTSPAlgorithms(unittest.TestCase):
    """Pengujian unit untuk memastikan akurasi eksak dan validitas seluruh tur."""

    def test_surakarta_case_study_validity_and_optimality(self) -> None:
        locations, dist_matrix = get_surakarta_data()
        n = len(locations)
        self.assertEqual(n, 8)

        bf_route, bf_dist = solve_tsp_brute_force(dist_matrix, start=0, max_n=9)
        hk_route, hk_dist = solve_tsp_held_karp(dist_matrix, start=0)
        nn_route, nn_dist = solve_tsp_nearest_neighbor(dist_matrix, start=0)

        self.assertTrue(is_valid_tour(bf_route, n=n, start=0))
        self.assertTrue(is_valid_tour(hk_route, n=n, start=0))
        self.assertTrue(is_valid_tour(nn_route, n=n, start=0))

        self.assertAlmostEqual(bf_dist, hk_dist, places=6)
        self.assertGreaterEqual(nn_dist + 1e-9, hk_dist)

    def test_held_karp_matches_brute_force_on_random_instances(self) -> None:
        for n in range(4, 10):
            for seed in (1, 2, 3):
                points = generate_random_points(n=n, seed=seed * 10 + n)
                dist_matrix = compute_euclidean_matrix(points)

                bf_route, bf_dist = solve_tsp_brute_force(dist_matrix, start=0, max_n=9)
                hk_route, hk_dist = solve_tsp_held_karp(dist_matrix, start=0)
                nn_route, nn_dist = solve_tsp_nearest_neighbor(dist_matrix, start=0)

                self.assertTrue(is_valid_tour(bf_route, n=n, start=0))
                self.assertTrue(is_valid_tour(hk_route, n=n, start=0))
                self.assertTrue(is_valid_tour(nn_route, n=n, start=0))

                self.assertAlmostEqual(bf_dist, hk_dist, places=6)
                self.assertGreaterEqual(nn_dist + 1e-9, hk_dist)

    def test_brute_force_raises_above_max_n(self) -> None:
        points = generate_random_points(n=10, seed=7)
        dist_matrix = compute_euclidean_matrix(points)
        with self.assertRaises(ValueError):
            solve_tsp_brute_force(dist_matrix, start=0, max_n=9)


if __name__ == "__main__":
    unittest.main()

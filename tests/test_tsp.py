"""
Unit test untuk memvalidasi kebenaran implementasi Brute Force, Held-Karp DP,
Greedy Nearest Neighbor, NN + 2-opt, jarak Haversine, serta data Kota Surakarta.
"""

import unittest
import numpy as np

from src.brute_force import solve_tsp_brute_force
from src.data_surakarta import get_surakarta_data, get_surakarta_haversine_data
from src.held_karp import solve_tsp_held_karp
from src.nearest_neighbor import solve_tsp_nearest_neighbor
from src.two_opt import solve_tsp_nn_two_opt_with_stats
from src.utils import (
    compute_euclidean_matrix,
    generate_clustered_points,
    generate_random_points,
    is_valid_tour,
)


class TestTSPAlgorithms(unittest.TestCase):
    """Pengujian unit untuk memastikan akurasi eksak, perbaikan 2-opt, dan validitas seluruh tur."""

    def test_surakarta_case_study_validity_and_optimality(self) -> None:
        locations, dist_matrix = get_surakarta_data()
        n = len(locations)
        self.assertEqual(n, 8)

        bf_route, bf_dist = solve_tsp_brute_force(dist_matrix, start=0, max_n=9)
        hk_route, hk_dist = solve_tsp_held_karp(dist_matrix, start=0)
        nn_route, nn_dist = solve_tsp_nearest_neighbor(dist_matrix, start=0)
        opt_route, opt_dist, _ = solve_tsp_nn_two_opt_with_stats(dist_matrix, start=0)

        for route in (bf_route, hk_route, nn_route, opt_route):
            self.assertTrue(is_valid_tour(route, n=n, start=0))

        self.assertAlmostEqual(bf_dist, hk_dist, places=6)
        self.assertGreaterEqual(nn_dist + 1e-9, hk_dist)
        self.assertGreaterEqual(opt_dist + 1e-9, hk_dist)
        self.assertLessEqual(opt_dist, nn_dist + 1e-9)

    def test_surakarta_haversine_16_points(self) -> None:
        names, dist_matrix, coords = get_surakarta_haversine_data()
        n = len(names)
        self.assertEqual(n, 16)
        self.assertEqual(coords.shape, (16, 2))
        self.assertTrue(np.allclose(dist_matrix, dist_matrix.T, atol=1e-9))
        self.assertTrue(np.allclose(np.diag(dist_matrix), 0.0))

        hk_route, hk_dist = solve_tsp_held_karp(dist_matrix, start=0)
        nn_route, nn_dist = solve_tsp_nearest_neighbor(dist_matrix, start=0)
        opt_route, opt_dist, _ = solve_tsp_nn_two_opt_with_stats(dist_matrix, start=0)

        for route in (hk_route, nn_route, opt_route):
            self.assertTrue(is_valid_tour(route, n=n, start=0))

        self.assertGreaterEqual(nn_dist + 1e-9, hk_dist)
        self.assertGreaterEqual(opt_dist + 1e-9, hk_dist)
        self.assertLessEqual(opt_dist, nn_dist + 1e-9)

    def test_held_karp_and_two_opt_on_random_and_clustered_instances(self) -> None:
        for n in range(4, 10):
            for seed in (1, 2):
                for generator in (generate_random_points, generate_clustered_points):
                    points = generator(n=n, seed=seed * 10 + n)
                    dist_matrix = compute_euclidean_matrix(points)

                    bf_route, bf_dist = solve_tsp_brute_force(dist_matrix, start=0, max_n=9)
                    hk_route, hk_dist = solve_tsp_held_karp(dist_matrix, start=0)
                    nn_route, nn_dist = solve_tsp_nearest_neighbor(dist_matrix, start=0)
                    opt_route, opt_dist, _ = solve_tsp_nn_two_opt_with_stats(dist_matrix, start=0)

                    for route in (bf_route, hk_route, nn_route, opt_route):
                        self.assertTrue(is_valid_tour(route, n=n, start=0))

                    self.assertAlmostEqual(bf_dist, hk_dist, places=6)
                    self.assertGreaterEqual(nn_dist + 1e-9, hk_dist)
                    self.assertGreaterEqual(opt_dist + 1e-9, hk_dist)
                    self.assertLessEqual(opt_dist, nn_dist + 1e-9)

    def test_brute_force_raises_above_max_n(self) -> None:
        points = generate_random_points(n=10, seed=7)
        dist_matrix = compute_euclidean_matrix(points)
        with self.assertRaises(ValueError):
            solve_tsp_brute_force(dist_matrix, start=0, max_n=9)


if __name__ == "__main__":
    unittest.main()

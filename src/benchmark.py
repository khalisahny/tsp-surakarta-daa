"""
Modul pengujian studi kasus 8 lokasi Surakarta dan benchmark skalabilitas TSP.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .brute_force import solve_tsp_brute_force
from .data_surakarta import get_surakarta_data
from .held_karp import solve_tsp_held_karp
from .nearest_neighbor import solve_tsp_nearest_neighbor
from .utils import (
    compute_euclidean_matrix,
    format_route_names,
    generate_random_points,
    is_valid_tour,
)


def measure_execution_ms(
    solver_fn: Callable[..., Tuple[List[int], float]],
    dist_matrix: np.ndarray,
    repeats: int = 1,
    **kwargs: Any,
) -> Tuple[List[int], float, float]:
    """
    Mengukur waktu eksekusi solver TSP dalam milidetik (ms) menggunakan time.perf_counter().
    Mengembalikan (route, total_distance, median_elapsed_ms).
    """
    timings_ms: List[float] = []
    route: List[int] = []
    total_distance = 0.0

    for _ in range(repeats):
        t_start = time.perf_counter()
        route, total_distance = solver_fn(dist_matrix, **kwargs)
        t_end = time.perf_counter()
        timings_ms.append((t_end - t_start) * 1000.0)

    median_ms = float(np.median(timings_ms))
    return route, float(total_distance), median_ms


def compute_gap_percent(heuristic_dist: float, optimal_dist: float) -> float:
    """Menghitung persentase gap error (%) solusi heuristik terhadap solusi optimal."""
    if optimal_dist <= 0:
        return 0.0
    return ((heuristic_dist - optimal_dist) / optimal_dist) * 100.0


def run_surakarta_case_study(repeats: int = 5) -> pd.DataFrame:
    """
    Menjalankan studi kasus pengantaran paket pada 8 lokasi nyata di Kota Surakarta.
    Membandingkan Brute Force, Dynamic Programming (Held-Karp), dan Greedy (Nearest Neighbor).
    """
    locations, dist_matrix = get_surakarta_data()
    n = len(locations)
    start_node = 0  # Hub Expedisi Jebres

    algorithms: List[Tuple[str, Callable[..., Tuple[List[int], float]], Dict[str, Any]]] = [
        ("Brute Force (O(N!))", solve_tsp_brute_force, {"start": start_node, "max_n": 9}),
        ("Dynamic Programming (Held-Karp)", solve_tsp_held_karp, {"start": start_node}),
        ("Greedy (Nearest Neighbor)", solve_tsp_nearest_neighbor, {"start": start_node}),
    ]

    records: List[Dict[str, Any]] = []
    dp_distance: Optional[float] = None
    greedy_distance: Optional[float] = None

    print("=" * 80)
    print("STUDI KASUS TSP: RUTE PENGANTARAN PAKET KURIR KOTA SURAKARTA (8 LOKASI)")
    print("=" * 80)

    for algo_name, solver_fn, kwargs in algorithms:
        route, total_dist, elapsed_ms = measure_execution_ms(
            solver_fn, dist_matrix, repeats=repeats, **kwargs
        )
        if not is_valid_tour(route, n=n, start=start_node):
            raise AssertionError(f"Rute tidak valid dihasilkan oleh {algo_name}: {route}")

        route_names = format_route_names(route, locations)

        if "Held-Karp" in algo_name:
            dp_distance = total_dist
        elif "Greedy" in algo_name:
            greedy_distance = total_dist

        print(f"\n[{algo_name}]")
        print(f"  Urutan Rute   : {route_names}")
        print(f"  Indeks Rute   : {route}")
        print(f"  Total Jarak   : {total_dist:.2f} km")
        print(f"  Waktu Eksekusi: {elapsed_ms:.4f} ms")

        records.append(
            {
                "Algoritma": algo_name,
                "Total_Jarak_km": round(total_dist, 4),
                "Waktu_ms": round(elapsed_ms, 4),
                "Rute_Indeks": str(route),
                "Rute_Lokasi": route_names,
            }
        )

    assert dp_distance is not None and greedy_distance is not None
    gap_error_pct = compute_gap_percent(greedy_distance, dp_distance)

    print("\n" + "-" * 80)
    print(f"Solusi Optimal Global (DP Held-Karp) : {dp_distance:.2f} km")
    print(f"Solusi Heuristik (Greedy NN)         : {greedy_distance:.2f} km")
    print(f"Persentase Gap Error Greedy vs DP    : {gap_error_pct:.2f}%")
    print("-" * 80)

    return pd.DataFrame(records)


def run_scalability_benchmark(
    n_values: Sequence[int] = (5, 6, 7, 8, 9, 10, 12, 14, 16),
    seed: int = 42,
    repeats: int = 3,
    output_csv: Optional[Path] = Path("results/benchmark_skalabilitas.csv"),
) -> pd.DataFrame:
    """
    Menjalankan simulasi benchmark otomatis pada titik acak 2D (jarak Euclidean)
    untuk mengukur skalabilitas waktu eksekusi dan jarak di berbagai ukuran N.
    Brute Force hanya dijalankan untuk N <= 9.
    """
    print("\n" + "=" * 80)
    print("PENGUJIAN SKALABILITAS TSP (TITIK ACAK 2D EUCLIDEAN)")
    print("=" * 80)

    rows: List[Dict[str, Any]] = []

    for n in n_values:
        points = generate_random_points(n=n, seed=seed + n, scale=100.0)
        dist_matrix = compute_euclidean_matrix(points)

        # 1. Brute Force (khusus N <= 9)
        if n <= 9:
            bf_repeats = repeats if n <= 8 else 1
            bf_route, bf_dist, bf_time = measure_execution_ms(
                solve_tsp_brute_force, dist_matrix, repeats=bf_repeats, start=0, max_n=9
            )
            if not is_valid_tour(bf_route, n=n, start=0):
                raise AssertionError(f"Brute Force rute tidak valid pada N={n}")
        else:
            bf_dist = np.nan
            bf_time = np.nan

        # 2. Dynamic Programming (Held-Karp)
        hk_repeats = repeats if n <= 12 else 1
        hk_route, hk_dist, hk_time = measure_execution_ms(
            solve_tsp_held_karp, dist_matrix, repeats=hk_repeats, start=0
        )
        if not is_valid_tour(hk_route, n=n, start=0):
            raise AssertionError(f"Held-Karp rute tidak valid pada N={n}")

        # Validasi konsistensi: untuk N <= 9, jarak Brute Force dan Held-Karp harus sama
        if n <= 9 and not np.isclose(bf_dist, hk_dist, rtol=1e-9, atol=1e-9):
            raise AssertionError(
                f"Ketidakcocokan solusi eksak pada N={n}: BF={bf_dist}, HK={hk_dist}"
            )

        # 3. Greedy (Nearest Neighbor)
        nn_route, nn_dist, nn_time = measure_execution_ms(
            solve_tsp_nearest_neighbor, dist_matrix, repeats=repeats, start=0
        )
        if not is_valid_tour(nn_route, n=n, start=0):
            raise AssertionError(f"Greedy NN rute tidak valid pada N={n}")

        gap_pct = compute_gap_percent(nn_dist, hk_dist)

        rows.append(
            {
                "N": n,
                "BruteForce_Waktu_ms": bf_time,
                "HeldKarp_Waktu_ms": hk_time,
                "Greedy_Waktu_ms": nn_time,
                "BruteForce_Jarak": bf_dist,
                "HeldKarp_Jarak": hk_dist,
                "Greedy_Jarak": nn_dist,
                "Gap_Greedy_Pct": gap_pct,
            }
        )
        print(
            f"Selesai N={n:2d} | "
            f"BF: {bf_time:10.4f} ms | "
            f"DP: {hk_time:10.4f} ms | "
            f"Greedy: {nn_time:8.4f} ms | "
            f"Gap: {gap_pct:6.2f}%"
            if not np.isnan(bf_time)
            else f"Selesai N={n:2d} | "
            f"BF:    Skipped | "
            f"DP: {hk_time:10.4f} ms | "
            f"Greedy: {nn_time:8.4f} ms | "
            f"Gap: {gap_pct:6.2f}%"
        )

    df = pd.DataFrame(rows)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)

    print("\nTabel Ringkasan Benchmark (pandas.DataFrame):")
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return df


def plot_scalability_comparison(
    df: pd.DataFrame,
    output_path: Path = Path("figures/perbandingan_waktu_tsp.png"),
    show_plot: bool = False,
) -> Path:
    """
    Membuat grafik garis perbandingan waktu eksekusi ketiga algoritma TSP
    dengan sumbu Y dalam skala logaritma menggunakan matplotlib.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot Brute Force hanya untuk titik N yang valid (N <= 9)
    bf_valid = df.dropna(subset=["BruteForce_Waktu_ms"])
    ax.plot(
        bf_valid["N"],
        bf_valid["BruteForce_Waktu_ms"],
        marker="o",
        linewidth=2.2,
        markersize=7,
        color="#d62728",
        label="Brute Force - O(N!) [N <= 9]",
    )

    # Plot Held-Karp DP
    ax.plot(
        df["N"],
        df["HeldKarp_Waktu_ms"],
        marker="s",
        linewidth=2.2,
        markersize=7,
        color="#1f77b4",
        label="Dynamic Programming Held-Karp - O(N²·2^N)",
    )

    # Plot Greedy Nearest Neighbor
    ax.plot(
        df["N"],
        df["Greedy_Waktu_ms"],
        marker="^",
        linewidth=2.2,
        markersize=7,
        color="#2ca02c",
        label="Greedy Nearest Neighbor - O(N²)",
    )

    # Konfigurasi sumbu Y logaritmik & estetika grafik
    ax.set_yscale("log")
    ax.set_xticks(df["N"].tolist())
    ax.set_xlabel("Jumlah Lokasi / Titik (N)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Waktu Eksekusi (ms) - Skala Logaritma", fontsize=11, fontweight="bold")
    ax.set_title(
        "Perbandingan Skalabilitas Waktu Eksekusi Algoritma TSP\n"
        "(Brute Force vs Dynamic Programming Held-Karp vs Greedy Nearest Neighbor)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="upper left", frameon=True, fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    print(f"\nGrafik perbandingan waktu eksekusi disimpan ke: {output_path}")
    return output_path

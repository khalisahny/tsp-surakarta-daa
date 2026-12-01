"""
Modul pengujian studi kasus Surakarta (matriks manual & koordinat GPS Haversine),
benchmark skalabilitas (waktu & memori tracemalloc), serta eksperimen artikel E1-E4.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import time
import tracemalloc

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .brute_force import solve_tsp_brute_force
from .data_surakarta import get_surakarta_data, get_surakarta_haversine_data
from .held_karp import solve_tsp_held_karp
from .nearest_neighbor import solve_tsp_nearest_neighbor
from .two_opt import solve_tsp_nn_two_opt_with_stats
from .utils import (
    compute_euclidean_matrix,
    format_route_names,
    generate_random_points,
    is_valid_tour,
)


def measure_execution_metrics(
    solver_fn: Callable[..., Tuple[Any, ...]],
    dist_matrix: np.ndarray,
    repeats: int = 1,
    measure_memory: bool = True,
    **kwargs: Any,
) -> Tuple[List[int], float, float, float, int]:
    """
    Mengukur waktu eksekusi presisi (ms) via time.perf_counter() dan puncak alokasi memori (KB)
    via tracemalloc secara terpisah agar overhead tracemalloc tidak memengaruhi hasil waktu.

    Mengembalikan:
        (route, total_distance, median_time_ms, peak_memory_kb, iterations)
    """
    timings_ms: List[float] = []
    route: List[int] = []
    total_distance = 0.0
    iterations = 0

    for _ in range(repeats):
        t_start = time.perf_counter()
        result = solver_fn(dist_matrix, **kwargs)
        t_end = time.perf_counter()
        timings_ms.append((t_end - t_start) * 1000.0)

        route = result[0]
        total_distance = float(result[1])
        iterations = int(result[2]) if len(result) > 2 else 0

    median_ms = float(np.median(timings_ms))

    peak_kb = 0.0
    if measure_memory:
        tracemalloc.start()
        _ = solver_fn(dist_matrix, **kwargs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kb = peak_bytes / 1024.0

    return route, total_distance, median_ms, peak_kb, iterations


def compute_gap_percent(heuristic_dist: float, optimal_dist: float) -> float:
    """Menghitung persentase gap error (%) solusi heuristik terhadap solusi optimal."""
    if optimal_dist <= 0:
        return 0.0
    return ((heuristic_dist - optimal_dist) / optimal_dist) * 100.0


def _run_case_study_suite(
    title: str,
    locations: Sequence[str],
    dist_matrix: np.ndarray,
    repeats: int = 5,
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Helper bersama untuk menjalankan dan mencetak perbandingan algoritma pada satu set lokasi."""
    n = len(locations)
    start_node = 0  # Hub Expedisi Jebres

    algorithms: List[Tuple[str, Callable[..., Tuple[Any, ...]], Dict[str, Any]]] = []
    if n <= 9:
        algorithms.append(
            ("Brute Force (O(N!))", solve_tsp_brute_force, {"start": start_node, "max_n": 9})
        )
    algorithms.extend(
        [
            ("Dynamic Programming (Held-Karp)", solve_tsp_held_karp, {"start": start_node}),
            ("Greedy (Nearest Neighbor)", solve_tsp_nearest_neighbor, {"start": start_node}),
            ("NN + 2-opt", solve_tsp_nn_two_opt_with_stats, {"start": start_node}),
        ]
    )

    records: List[Dict[str, Any]] = []
    dp_distance: Optional[float] = None
    nn_distance: Optional[float] = None
    two_opt_distance: Optional[float] = None

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    for algo_name, solver_fn, kwargs in algorithms:
        route, total_dist, elapsed_ms, peak_kb, iters = measure_execution_metrics(
            solver_fn, dist_matrix, repeats=repeats, measure_memory=True, **kwargs
        )
        if not is_valid_tour(route, n=n, start=start_node):
            raise AssertionError(f"Rute tidak valid dihasilkan oleh {algo_name}: {route}")

        route_names = format_route_names(route, locations)

        if "Held-Karp" in algo_name:
            dp_distance = total_dist
        elif "Nearest Neighbor" in algo_name:
            nn_distance = total_dist
        elif "2-opt" in algo_name:
            two_opt_distance = total_dist

        print(f"\n[{algo_name}]")
        print(f"  Urutan Rute   : {route_names}")
        print(f"  Indeks Rute   : {route}")
        print(f"  Total Jarak   : {total_dist:.2f} km")
        print(f"  Waktu Eksekusi: {elapsed_ms:.4f} ms")
        print(f"  Memori Puncak : {peak_kb:.2f} KB")
        if "2-opt" in algo_name:
            print(f"  Iterasi 2-opt : {iters}")

        records.append(
            {
                "Algoritma": algo_name,
                "Total_Jarak_km": round(total_dist, 4),
                "Waktu_ms": round(elapsed_ms, 4),
                "Memori_KB": round(peak_kb, 2),
                "Iterasi_2opt": iters,
                "Rute_Indeks": str(route),
                "Rute_Lokasi": route_names,
            }
        )

    assert dp_distance is not None and nn_distance is not None and two_opt_distance is not None
    gap_nn = compute_gap_percent(nn_distance, dp_distance)
    gap_2opt = compute_gap_percent(two_opt_distance, dp_distance)

    print("\n" + "-" * 80)
    print(f"Solusi Optimal Global (DP Held-Karp) : {dp_distance:.2f} km")
    print(f"Solusi Heuristik (Greedy NN)         : {nn_distance:.2f} km (Gap Error: {gap_nn:.2f}%)")
    print(f"Solusi Heuristik (NN + 2-opt)        : {two_opt_distance:.2f} km (Gap Error: {gap_2opt:.2f}%)")
    print("-" * 80)

    df = pd.DataFrame(records)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df


def run_surakarta_case_study(repeats: int = 5) -> pd.DataFrame:
    """
    Studi kasus utama 8 lokasi nyata di Kota Surakarta menggunakan matriks jarak manual.
    """
    locations, dist_matrix = get_surakarta_data()
    return _run_case_study_suite(
        title=f"STUDI KASUS TSP: RUTE PENGANTARAN KURIR KOTA SURAKARTA ({len(locations)} LOKASI - MATRIKS MANUAL)",
        locations=locations,
        dist_matrix=dist_matrix,
        repeats=repeats,
        output_csv=Path("results/kasus_nyata_surakarta_8.csv"),
    )


def run_surakarta_haversine_case_study(repeats: int = 3) -> pd.DataFrame:
    """
    Eksperimen E4: Studi kasus nyata 16 titik koordinat GPS Kota Surakarta dengan jarak Haversine.
    """
    locations, dist_matrix, _ = get_surakarta_haversine_data()
    return _run_case_study_suite(
        title=f"EKSPERIMEN E4: STUDI KASUS KOTA SURAKARTA ({len(locations)} TITIK GPS - JARAK HAVERSINE)",
        locations=locations,
        dist_matrix=dist_matrix,
        repeats=repeats,
        output_csv=Path("results/e4_kasus_nyata_haversine_16.csv"),
    )


def run_scalability_benchmark(
    n_values: Sequence[int] = (5, 6, 7, 8, 9, 10, 12, 14, 16),
    seed: int = 42,
    repeats: int = 3,
    output_csv: Optional[Path] = Path("results/benchmark_skalabilitas.csv"),
) -> pd.DataFrame:
    """
    Simulasi benchmark otomatis pada titik acak 2D (jarak Euclidean) untuk mengukur
    waktu eksekusi, puncak memori (tracemalloc), jarak, dan gap error di berbagai ukuran N.
    Brute Force hanya dijalankan untuk N <= 9.
    """
    print("\n" + "=" * 80)
    print("EKSPERIMEN E2 (RINGKAS): SKALABILITAS WAKTU & MEMORI (TITIK ACAK 2D EUCLIDEAN)")
    print("=" * 80)

    rows: List[Dict[str, Any]] = []

    for n in n_values:
        points = generate_random_points(n=n, seed=seed + n, scale=100.0)
        dist_matrix = compute_euclidean_matrix(points)

        # 1. Brute Force (khusus N <= 9)
        if n <= 9:
            bf_repeats = repeats if n <= 8 else 1
            bf_route, bf_dist, bf_time, bf_mem, _ = measure_execution_metrics(
                solve_tsp_brute_force,
                dist_matrix,
                repeats=bf_repeats,
                measure_memory=True,
                start=0,
                max_n=9,
            )
            if not is_valid_tour(bf_route, n=n, start=0):
                raise AssertionError(f"Brute Force rute tidak valid pada N={n}")
        else:
            bf_dist = np.nan
            bf_time = np.nan
            bf_mem = np.nan

        # 2. Dynamic Programming (Held-Karp)
        hk_repeats = repeats if n <= 12 else 1
        hk_route, hk_dist, hk_time, hk_mem, _ = measure_execution_metrics(
            solve_tsp_held_karp,
            dist_matrix,
            repeats=hk_repeats,
            measure_memory=True,
            start=0,
        )
        if not is_valid_tour(hk_route, n=n, start=0):
            raise AssertionError(f"Held-Karp rute tidak valid pada N={n}")

        # Validasi konsistensi: pada N <= 9, jarak Brute Force dan Held-Karp harus identik
        if n <= 9 and not np.isclose(bf_dist, hk_dist, rtol=1e-9, atol=1e-9):
            raise AssertionError(
                f"Ketidakcocokan solusi eksak pada N={n}: BF={bf_dist}, HK={hk_dist}"
            )

        # 3. Greedy (Nearest Neighbor)
        nn_route, nn_dist, nn_time, nn_mem, _ = measure_execution_metrics(
            solve_tsp_nearest_neighbor,
            dist_matrix,
            repeats=repeats,
            measure_memory=True,
            start=0,
        )
        if not is_valid_tour(nn_route, n=n, start=0):
            raise AssertionError(f"Greedy NN rute tidak valid pada N={n}")

        # 4. Heuristik dengan Perbaikan Lokal (NN + 2-opt)
        opt_route, opt_dist, opt_time, opt_mem, opt_iters = measure_execution_metrics(
            solve_tsp_nn_two_opt_with_stats,
            dist_matrix,
            repeats=repeats,
            measure_memory=True,
            start=0,
        )
        if not is_valid_tour(opt_route, n=n, start=0):
            raise AssertionError(f"NN + 2-opt rute tidak valid pada N={n}")
        if opt_dist + 1e-9 < hk_dist:
            raise AssertionError(
                f"Bug pada 2-opt (N={n}): hasil {opt_dist} lebih kecil dari optimal {hk_dist}"
            )

        gap_nn = compute_gap_percent(nn_dist, hk_dist)
        gap_2opt = compute_gap_percent(opt_dist, hk_dist)

        rows.append(
            {
                "N": n,
                "BF_Waktu_ms": bf_time,
                "HK_Waktu_ms": hk_time,
                "NN_Waktu_ms": nn_time,
                "TwoOpt_Waktu_ms": opt_time,
                "BF_Memori_KB": bf_mem,
                "HK_Memori_KB": hk_mem,
                "NN_Memori_KB": nn_mem,
                "TwoOpt_Memori_KB": opt_mem,
                "HK_Jarak": hk_dist,
                "NN_Jarak": nn_dist,
                "TwoOpt_Jarak": opt_dist,
                "Gap_NN_Pct": gap_nn,
                "Gap_2opt_Pct": gap_2opt,
                "Iterasi_2opt": opt_iters,
            }
        )

        bf_str = f"{bf_time:9.4f} ms" if not np.isnan(bf_time) else "   Skipped  "
        print(
            f"N={n:2d} | BF: {bf_str} | DP: {hk_time:9.4f} ms ({hk_mem:7.1f} KB) | "
            f"NN: {nn_time:7.4f} ms (Gap {gap_nn:5.2f}%) | "
            f"2-opt: {opt_time:7.4f} ms (Gap {gap_2opt:5.2f}%, iter={opt_iters})"
        )

    df = pd.DataFrame(rows)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)

    print("\nTabel Ringkasan Benchmark (pandas.DataFrame):")
    with pd.option_context("display.max_columns", None, "display.width", 180):
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return df


def run_article_experiments(
    e1_instances: int = 10,
    e2_instances: int = 10,
    e3_instances: int = 5,
) -> Dict[str, pd.DataFrame]:
    """
    Menjalankan rancangan eksperimen lengkap untuk artikel ilmiah (E1, E2, dan E3):
    - E1: Kualitas vs Optimal (NN & NN+2-opt terhadap Held-Karp pada banyak seed).
    - E2: Skalabilitas Waktu & Memori naik sampai batas Held-Karp (hingga N = 20).
    - E3: Heuristik Skala Besar (NN vs NN+2-opt untuk N = 50, 100, 200, 500).
    """
    # --- E1: Kualitas vs Optimal (rata-rata & simpangan baku Gap %) ---
    print("\n" + "=" * 80)
    print(f"EKSPERIMEN E1: KUALITAS VS OPTIMAL ({e1_instances} INSTANCE PER UKURAN N)")
    print("=" * 80)

    e1_rows: List[Dict[str, Any]] = []
    for n in (5, 8, 10, 12, 14, 16, 18):
        nn_gaps: List[float] = []
        opt_gaps: List[float] = []
        opt_iters: List[int] = []

        for seed in range(1, e1_instances + 1):
            points = generate_random_points(n=n, seed=seed * 100 + n)
            dist_matrix = compute_euclidean_matrix(points)

            _, hk_dist = solve_tsp_held_karp(dist_matrix, start=0)
            _, nn_dist = solve_tsp_nearest_neighbor(dist_matrix, start=0)
            _, opt_dist, iters = solve_tsp_nn_two_opt_with_stats(dist_matrix, start=0)

            nn_gaps.append(compute_gap_percent(nn_dist, hk_dist))
            opt_gaps.append(compute_gap_percent(opt_dist, hk_dist))
            opt_iters.append(iters)

        e1_rows.append(
            {
                "N": n,
                "Instances": e1_instances,
                "Gap_NN_Mean_Pct": float(np.mean(nn_gaps)),
                "Gap_NN_Std_Pct": float(np.std(nn_gaps, ddof=1)) if e1_instances > 1 else 0.0,
                "Gap_2opt_Mean_Pct": float(np.mean(opt_gaps)),
                "Gap_2opt_Std_Pct": float(np.std(opt_gaps, ddof=1)) if e1_instances > 1 else 0.0,
                "Iterasi_2opt_Mean": float(np.mean(opt_iters)),
            }
        )

    df_e1 = pd.DataFrame(e1_rows)
    Path("results").mkdir(parents=True, exist_ok=True)
    df_e1.to_csv("results/e1_kualitas_vs_optimal.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(df_e1.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # --- E2: Skalabilitas Waktu & Memori hingga Batas Held-Karp (N = 5 .. 20) ---
    print("\n" + "=" * 80)
    print(f"EKSPERIMEN E2: SKALABILITAS WAKTU & MEMORI HINGGA BATAS HELD-KARP (N <= 20)")
    print("=" * 80)

    e2_rows: List[Dict[str, Any]] = []
    for n in (5, 8, 10, 12, 14, 16, 18, 20):
        trials = e2_instances if n <= 18 else min(e2_instances, 3)
        hk_times: List[float] = []
        nn_times: List[float] = []
        opt_times: List[float] = []
        hk_mem_kb = 0.0
        nn_mem_kb = 0.0
        opt_mem_kb = 0.0

        for seed in range(1, trials + 1):
            points = generate_random_points(n=n, seed=seed * 200 + n)
            dist_matrix = compute_euclidean_matrix(points)
            trace_now = seed == 1

            _, _, hk_ms, hk_kb, _ = measure_execution_metrics(
                solve_tsp_held_karp,
                dist_matrix,
                repeats=1,
                measure_memory=trace_now,
                start=0,
            )
            _, _, nn_ms, nn_kb, _ = measure_execution_metrics(
                solve_tsp_nearest_neighbor,
                dist_matrix,
                repeats=1,
                measure_memory=trace_now,
                start=0,
            )
            _, _, opt_ms, opt_kb, _ = measure_execution_metrics(
                solve_tsp_nn_two_opt_with_stats,
                dist_matrix,
                repeats=1,
                measure_memory=trace_now,
                start=0,
            )

            hk_times.append(hk_ms)
            nn_times.append(nn_ms)
            opt_times.append(opt_ms)
            if trace_now:
                hk_mem_kb, nn_mem_kb, opt_mem_kb = hk_kb, nn_kb, opt_kb

        e2_rows.append(
            {
                "N": n,
                "Instances": trials,
                "HK_Waktu_Mean_ms": float(np.mean(hk_times)),
                "HK_Waktu_Std_ms": float(np.std(hk_times, ddof=1)) if trials > 1 else 0.0,
                "HK_Memori_KB": hk_mem_kb,
                "HK_Memori_MB": hk_mem_kb / 1024.0,
                "NN_Waktu_Mean_ms": float(np.mean(nn_times)),
                "NN_Memori_KB": nn_mem_kb,
                "TwoOpt_Waktu_Mean_ms": float(np.mean(opt_times)),
                "TwoOpt_Memori_KB": opt_mem_kb,
            }
        )

    df_e2 = pd.DataFrame(e2_rows)
    df_e2.to_csv("results/e2_skalabilitas_waktu_memori.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(df_e2.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # --- E3: Heuristik Skala Besar (N = 50, 100, 200, 500) ---
    print("\n" + "=" * 80)
    print(f"EKSPERIMEN E3: HEURISTIK SKALA BESAR ({e3_instances} INSTANCE PER UKURAN N)")
    print("=" * 80)

    e3_rows: List[Dict[str, Any]] = []
    for n in (50, 100, 200, 500):
        nn_dists: List[float] = []
        opt_dists: List[float] = []
        nn_times: List[float] = []
        opt_times: List[float] = []
        improvements: List[float] = []
        iters_list: List[int] = []

        for seed in range(1, e3_instances + 1):
            points = generate_random_points(n=n, seed=seed * 1000 + n)
            dist_matrix = compute_euclidean_matrix(points)

            _, nn_dist, nn_ms, _, _ = measure_execution_metrics(
                solve_tsp_nearest_neighbor, dist_matrix, repeats=1, measure_memory=False, start=0
            )
            _, opt_dist, opt_ms, _, iters = measure_execution_metrics(
                solve_tsp_nn_two_opt_with_stats, dist_matrix, repeats=1, measure_memory=False, start=0
            )

            improv_pct = ((nn_dist - opt_dist) / nn_dist) * 100.0
            nn_dists.append(nn_dist)
            opt_dists.append(opt_dist)
            nn_times.append(nn_ms)
            opt_times.append(opt_ms)
            improvements.append(improv_pct)
            iters_list.append(iters)

        e3_rows.append(
            {
                "N": n,
                "Instances": e3_instances,
                "NN_Jarak_Mean": float(np.mean(nn_dists)),
                "TwoOpt_Jarak_Mean": float(np.mean(opt_dists)),
                "Perbaikan_2opt_Mean_Pct": float(np.mean(improvements)),
                "NN_Waktu_Mean_ms": float(np.mean(nn_times)),
                "TwoOpt_Waktu_Mean_ms": float(np.mean(opt_times)),
                "Iterasi_2opt_Mean": float(np.mean(iters_list)),
            }
        )

    df_e3 = pd.DataFrame(e3_rows)
    df_e3.to_csv("results/e3_heuristik_skala_besar.csv", index=False)
    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(df_e3.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return {"E1": df_e1, "E2": df_e2, "E3": df_e3}


def plot_scalability_comparison(
    df: pd.DataFrame,
    output_path: Path = Path("figures/perbandingan_waktu_tsp.png"),
    show_plot: bool = False,
) -> Path:
    """
    Membuat grafik garis perbandingan waktu eksekusi keempat algoritma TSP
    dengan sumbu Y dalam skala logaritma menggunakan matplotlib.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    bf_valid = df.dropna(subset=["BF_Waktu_ms"])
    ax.plot(
        bf_valid["N"],
        bf_valid["BF_Waktu_ms"],
        marker="o",
        linewidth=2.2,
        markersize=7,
        color="#d62728",
        label="Brute Force - O(N!) [N <= 9]",
    )
    ax.plot(
        df["N"],
        df["HK_Waktu_ms"],
        marker="s",
        linewidth=2.2,
        markersize=7,
        color="#1f77b4",
        label="Dynamic Programming Held-Karp - O(N²·2^N)",
    )
    ax.plot(
        df["N"],
        df["NN_Waktu_ms"],
        marker="^",
        linewidth=2.2,
        markersize=7,
        color="#2ca02c",
        label="Greedy Nearest Neighbor - O(N²)",
    )
    ax.plot(
        df["N"],
        df["TwoOpt_Waktu_ms"],
        marker="D",
        linewidth=2.2,
        markersize=6.5,
        color="#ff7f0e",
        label="NN + 2-opt (Local Search)",
    )

    ax.set_yscale("log")
    ax.set_xticks(df["N"].tolist())
    ax.set_xlabel("Jumlah Lokasi / Titik (N)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Waktu Eksekusi (ms) - Skala Logaritma", fontsize=11, fontweight="bold")
    ax.set_title(
        "Perbandingan Skalabilitas Waktu Eksekusi Algoritma TSP\n"
        "(Brute Force vs Held-Karp DP vs Greedy NN vs NN + 2-opt)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.legend(loc="upper left", frameon=True, fontsize=9.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    print(f"\nGrafik perbandingan waktu eksekusi disimpan ke: {output_path}")
    return output_path


def plot_memory_and_quality_comparison(
    df: pd.DataFrame,
    memory_output: Path = Path("figures/perbandingan_memori_tsp.png"),
    gap_output: Path = Path("figures/perbandingan_gap_kualitas.png"),
    show_plot: bool = False,
) -> Tuple[Path, Path]:
    """
    Membuat grafik perbandingan penggunaan memori puncak (tracemalloc, skala logaritma)
    dan grafik perbandingan Gap Error (%) antara Greedy NN dan NN + 2-opt.
    """
    memory_output.parent.mkdir(parents=True, exist_ok=True)
    gap_output.parent.mkdir(parents=True, exist_ok=True)

    # 1. Grafik Memori Puncak (KB) - Skala Logaritma
    fig_mem, ax_mem = plt.subplots(figsize=(10, 6))
    bf_mem_valid = df.dropna(subset=["BF_Memori_KB"])
    ax_mem.plot(
        bf_mem_valid["N"],
        bf_mem_valid["BF_Memori_KB"],
        marker="o",
        linewidth=2.2,
        color="#d62728",
        label="Brute Force [N <= 9]",
    )
    ax_mem.plot(
        df["N"],
        df["HK_Memori_KB"],
        marker="s",
        linewidth=2.2,
        color="#1f77b4",
        label="Held-Karp DP - O(N·2^N)",
    )
    ax_mem.plot(
        df["N"],
        df["NN_Memori_KB"],
        marker="^",
        linewidth=2.2,
        color="#2ca02c",
        label="Greedy Nearest Neighbor - O(N)",
    )
    ax_mem.plot(
        df["N"],
        df["TwoOpt_Memori_KB"],
        marker="D",
        linewidth=2.2,
        color="#ff7f0e",
        label="NN + 2-opt",
    )
    ax_mem.set_yscale("log")
    ax_mem.set_xticks(df["N"].tolist())
    ax_mem.set_xlabel("Jumlah Lokasi / Titik (N)", fontsize=11, fontweight="bold")
    ax_mem.set_ylabel("Puncak Memori (KB) - Skala Logaritma", fontsize=11, fontweight="bold")
    ax_mem.set_title(
        "Perbandingan Puncak Penggunaan Memori Algoritma TSP (tracemalloc)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax_mem.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.6)
    ax_mem.legend(loc="upper left", frameon=True, fontsize=9.5)
    plt.tight_layout()
    fig_mem.savefig(memory_output, dpi=200)
    if show_plot:
        plt.show()
    else:
        plt.close(fig_mem)

    # 2. Grafik Gap Error (%) vs Held-Karp Optimal
    fig_gap, ax_gap = plt.subplots(figsize=(10, 5.5))
    ax_gap.plot(
        df["N"],
        df["Gap_NN_Pct"],
        marker="^",
        linewidth=2.2,
        color="#2ca02c",
        label="Greedy Nearest Neighbor (Gap %)",
    )
    ax_gap.plot(
        df["N"],
        df["Gap_2opt_Pct"],
        marker="D",
        linewidth=2.2,
        color="#ff7f0e",
        label="NN + 2-opt (Gap %)",
    )
    ax_gap.set_xticks(df["N"].tolist())
    ax_gap.set_xlabel("Jumlah Lokasi / Titik (N)", fontsize=11, fontweight="bold")
    ax_gap.set_ylabel("Gap Error terhadap Optimal DP (%)", fontsize=11, fontweight="bold")
    ax_gap.set_title(
        "Perbandingan Kualitas Rute: Gap Error Greedy NN vs NN + 2-opt",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax_gap.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
    ax_gap.legend(loc="upper left", frameon=True, fontsize=10)
    plt.tight_layout()
    fig_gap.savefig(gap_output, dpi=200)
    if show_plot:
        plt.show()
    else:
        plt.close(fig_gap)

    print(f"Grafik perbandingan memori disimpan ke        : {memory_output}")
    print(f"Grafik perbandingan gap kualitas disimpan ke  : {gap_output}")
    return memory_output, gap_output

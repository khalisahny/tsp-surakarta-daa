"""
Skrip utama (Entry Point) untuk menjalankan studi kasus TSP Surakarta (8 lokasi manual &
16 titik koordinat GPS Haversine), simulasi benchmark skalabilitas (waktu & memori),
serta eksperimen lengkap artikel ilmiah (--full-article).

Cara menjalankan:
    python main.py
    python main.py --full-article
    python main.py --show-plot
"""

from pathlib import Path
import argparse

from src.benchmark import (
    plot_memory_and_quality_comparison,
    plot_scalability_comparison,
    run_article_experiments,
    run_scalability_benchmark,
    run_surakarta_case_study,
    run_surakarta_haversine_case_study,
)


def parse_args() -> argparse.Namespace:
    """Mengurai argumen baris perintah opsional."""
    parser = argparse.ArgumentParser(
        description="Perbandingan Algoritma TSP pada Studi Kasus Kurir Surakarta."
    )
    parser.add_argument(
        "--show-plot",
        action="store_true",
        help="Tampilkan jendela grafik matplotlib secara interaktif setelah disimpan.",
    )
    parser.add_argument(
        "--full-article",
        action="store_true",
        help="Jalankan juga eksperimen multi-seed E1, E2 (hingga N=20), dan skala besar E3.",
    )
    return parser.parse_args()


def main() -> None:
    """Menjalankan seluruh alur studi kasus, benchmark skalabilitas, dan visualisasi."""
    args = parse_args()

    # 1. Studi kasus 8 lokasi nyata di Kota Surakarta (matriks jarak manual)
    run_surakarta_case_study(repeats=5)

    # 2. Eksperimen E4: 16 titik koordinat GPS Kota Surakarta (jarak Haversine)
    run_surakarta_haversine_case_study(repeats=3)

    # 3. Simulasi skalabilitas waktu & memori (tracemalloc) pada titik acak 2D Euclidean
    n_values = [5, 6, 7, 8, 9, 10, 12, 14, 16]
    df_benchmark = run_scalability_benchmark(
        n_values=n_values,
        seed=42,
        repeats=3,
        output_csv=Path("results/benchmark_skalabilitas.csv"),
    )

    # 4. Buat grafik perbandingan waktu (skala log), memori (skala log), & gap kualitas
    plot_scalability_comparison(
        df=df_benchmark,
        output_path=Path("figures/perbandingan_waktu_tsp.png"),
        show_plot=args.show_plot,
    )
    plot_memory_and_quality_comparison(
        df=df_benchmark,
        memory_output=Path("figures/perbandingan_memori_tsp.png"),
        gap_output=Path("figures/perbandingan_gap_kualitas.png"),
        show_plot=args.show_plot,
    )

    # 5. Opsional: eksperimen multi-seed E1, E2 (hingga N=20), & skala besar E3
    if args.full_article:
        run_article_experiments(e1_instances=10, e2_instances=10, e3_instances=5)


if __name__ == "__main__":
    main()

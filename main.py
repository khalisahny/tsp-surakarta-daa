"""
Skrip utama (Entry Point) untuk menjalankan studi kasus TSP Surakarta (8 lokasi)
dan simulasi benchmark skalabilitas (N = 5 s.d. 16).

Cara menjalankan:
    python main.py
"""

from pathlib import Path
import argparse

from src.benchmark import (
    plot_scalability_comparison,
    run_scalability_benchmark,
    run_surakarta_case_study,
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
    return parser.parse_args()


def main() -> None:
    """Menjalankan seluruh alur studi kasus dan benchmark skalabilitas."""
    args = parse_args()

    # 1. Jalankan studi kasus 8 lokasi nyata di Kota Surakarta
    run_surakarta_case_study(repeats=5)

    # 2. Jalankan simulasi skalabilitas pada titik acak 2D Euclidean
    n_values = [5, 6, 7, 8, 9, 10, 12, 14, 16]
    df_benchmark = run_scalability_benchmark(
        n_values=n_values,
        seed=42,
        repeats=3,
        output_csv=Path("results/benchmark_skalabilitas.csv"),
    )

    # 3. Buat grafik garis perbandingan waktu eksekusi (sumbu Y skala logaritma)
    plot_scalability_comparison(
        df=df_benchmark,
        output_path=Path("figures/perbandingan_waktu_tsp.png"),
        show_plot=args.show_plot,
    )


if __name__ == "__main__":
    main()

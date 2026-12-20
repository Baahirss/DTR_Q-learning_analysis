"""Create the README figures from the rerun thesis simulation results.

Usage:
    python scripts/make_readme_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from dtr_qlearn.plotting import plot_metric_by_sample_size  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FOLDER = PROJECT_ROOT / "app" / "thesis_results"
FIGURE_FOLDER = PROJECT_ROOT / "docs" / "figures"


def make_primary_figure(metric: str, file_name: str) -> None:
    # Draws one primary-simulation measure for the three treatment signals.
    summary = pd.read_csv(RESULTS_FOLDER / "primary_summary.csv")
    figure, axis = plt.subplots(figsize=(7, 4.5))
    plot_metric_by_sample_size(
        summary,
        metric,
        group_column="label",
        group_order=["small", "medium", "large"],
        axis=axis,
    )
    axis.legend(title="Treatment signal")
    axis.set_ylim(0, 100)
    figure.tight_layout()
    figure.savefig(FIGURE_FOLDER / file_name, dpi=150)
    plt.close(figure)


def main() -> None:
    # Creates every README figure.
    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)
    make_primary_figure("empirical_power", "primary_empirical_power.png")
    make_primary_figure("normalized_value_recovery", "primary_value_recovery.png")
    print(f"Figures saved in {FIGURE_FOLDER}.")


if __name__ == "__main__":
    main()

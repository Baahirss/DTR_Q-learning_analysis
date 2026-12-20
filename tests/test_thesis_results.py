"""Checks the rerun simulation results against the numbers printed in the thesis.

The expected values were copied from the final thesis PDF (Tables 10, 11 and 12
and the text of Section 3.2). The rerun results in app/thesis_results/ were
produced by scripts/reproduce_thesis_simulations.py with the original seeds.
Thesis percentages are rounded to one decimal place and power to whole
percentages, so the comparison allows a rounding difference of 0.05.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

RESULTS_FOLDER = Path(__file__).resolve().parents[1] / "app" / "thesis_results"
ROUNDING_TOLERANCE = 0.05

# (label, sample size, exact sequence accuracy, normalised value recovery, power)
THESIS_PRIMARY = [
    ("small", 50, 12.8, 17.3, 5),
    ("small", 263, 19.8, 48.5, 25),
    ("small", 600, 27.4, 65.5, 74),
    ("medium", 50, 15.2, 30.4, 12),
    ("medium", 263, 27.8, 68.1, 91),
    ("medium", 600, 37.9, 82.1, 100),
    ("large", 50, 21.4, 45.0, 39),
    ("large", 150, None, None, 100),
    ("large", 263, 37.0, 79.4, 100),
    ("large", 600, 45.6, 86.8, 100),
]

THESIS_STRUCTURE = [
    ("2_stages_2_treatments", 263, 55.0, 13.5, 2),
    ("2_stages_2_treatments", 600, 56.9, 18.7, 2),
    ("2_stages_3_treatments", 263, 40.2, 71.9, 70),
    ("2_stages_3_treatments", 600, 44.6, 79.9, 99),
    ("2_stages_4_treatments", 263, 29.3, 69.9, 92),
    ("2_stages_4_treatments", 600, 38.9, 82.6, 100),
    ("3_stages_3_treatments", 263, 12.4, -8.3, 2),
    ("3_stages_3_treatments", 600, 10.7, -6.8, 2),
    ("3_stages_4_treatments", 263, 9.8, 54.9, 62),
    ("3_stages_4_treatments", 600, 9.4, 62.8, 88),
    ("4_stages_4_treatments", 263, 2.9, -2.4, 3),
    ("4_stages_4_treatments", 600, 2.3, -4.6, 3),
]

THESIS_SENSITIVITY = [
    ("baseline", 263, 29.4, 70.9, 91),
    ("low_noise", 263, 35.6, 81.0, 100),
    ("high_noise", 263, 20.8, 51.9, 41),
    ("10_percent_missingness", 263, 28.5, 65.9, 93),
    ("20_percent_missingness", 263, 26.1, 59.3, 85),
    ("nonlinear_reward", 263, 30.3, 71.7, 97),
    ("low_noise", 600, None, 88.4, 100),
    ("high_noise", 600, None, 71.0, 90),
    ("10_percent_missingness", 600, None, 76.4, 100),
    ("20_percent_missingness", 600, None, 71.2, 100),
    ("nonlinear_reward", 600, None, 81.3, 100),
]

# Regret at a sample size of 263 from Table 12.
THESIS_SENSITIVITY_REGRET = {
    "baseline": 0.46,
    "low_noise": 0.30,
    "high_noise": 0.77,
    "10_percent_missingness": 0.54,
    "20_percent_missingness": 0.65,
    "nonlinear_reward": 0.53,
}


def load_summary(name: str) -> pd.DataFrame:
    # Reads one rerun summary, or skips the test when it has not been generated.
    path = RESULTS_FOLDER / f"{name}_summary.csv"

    if not path.exists():
        pytest.skip(f"{path.name} has not been generated.")

    return pd.read_csv(path).set_index(["label", "sample_size"])


def check_row(summary, label, sample_size, accuracy, recovery, power):
    # Compares one rerun summary row with the rounded thesis values.
    row = summary.loc[(label, sample_size)]

    if accuracy is not None:
        assert row["exact_sequence_accuracy_mean"] == pytest.approx(
            accuracy, abs=ROUNDING_TOLERANCE
        )

    if recovery is not None:
        assert row["normalized_value_recovery_mean"] == pytest.approx(
            recovery, abs=ROUNDING_TOLERANCE
        )

    assert row["empirical_power"] == pytest.approx(power, abs=0.5)


@pytest.mark.parametrize(("label", "sample_size", "accuracy", "recovery", "power"), THESIS_PRIMARY)
def test_primary_simulation_matches_thesis(label, sample_size, accuracy, recovery, power):
    # Compares the rerun primary simulation with Table 10 and Section 3.2.1.
    check_row(load_summary("primary"), label, sample_size, accuracy, recovery, power)


@pytest.mark.parametrize(
    ("label", "sample_size", "accuracy", "recovery", "power"), THESIS_STRUCTURE
)
def test_structural_simulation_matches_thesis(label, sample_size, accuracy, recovery, power):
    # Compares the rerun structural simulation with Table 11.
    check_row(load_summary("structure"), label, sample_size, accuracy, recovery, power)


@pytest.mark.parametrize(
    ("label", "sample_size", "accuracy", "recovery", "power"), THESIS_SENSITIVITY
)
def test_sensitivity_simulation_matches_thesis(label, sample_size, accuracy, recovery, power):
    # Compares the rerun sensitivity simulation with Table 12 and Section 3.2.3.
    check_row(load_summary("sensitivity"), label, sample_size, accuracy, recovery, power)


@pytest.mark.parametrize(("label", "regret"), THESIS_SENSITIVITY_REGRET.items())
def test_sensitivity_regret_matches_thesis(label, regret):
    # Compares the rerun regret at 263 participants with Table 12.
    summary = load_summary("sensitivity")

    assert summary.loc[(label, 263), "regret_mean"] == pytest.approx(regret, abs=0.005)

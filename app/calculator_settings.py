"""Settings and checks for the sample-size calculator.

This module decides how a calculator configuration relates to the thesis:

- **Thesis setting rerun**: the design is one of the thesis simulation
  conditions and the thesis seeds are used, so 100 repetitions reproduce the
  thesis numbers.
- **New calculation**: every setting lies within the values tested in the
  thesis, but the combination or the seed differs.
- **Exploratory**: at least one setting lies outside the tested values. The
  simulator can run it, but the thesis did not study it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dtr_qlearn import (
    PRIMARY_EXPERIMENT,
    SENSITIVITY_EXPERIMENT,
    STRUCTURE_EXPERIMENT,
    SeedScheme,
    SimulationCondition,
)
from dtr_qlearn.settings import (
    RANDOM_SEED,
    SIMULATION_EFFECT_SIZES,
    SIMULATION_MISSINGNESS_LEVELS,
    SIMULATION_NOISE_LEVELS,
)

THESIS_RESULTS_FOLDER = Path(__file__).resolve().parent / "thesis_results"

TESTED_MINIMUM_SAMPLE_SIZE = 50
TESTED_MAXIMUM_SAMPLE_SIZE = 600
MAXIMUM_SAMPLE_SIZE = 2000

# Upper limit of repetitions times sample sizes for one interactive calculation.
MAXIMUM_FITS_PER_RUN = 1500

THESIS_SETTING = "Thesis setting rerun"
NEW_CALCULATION = "New calculation"
EXPLORATORY = "Exploratory"


@dataclass(frozen=True)
class CalculatorClassification:
    """How a calculator configuration relates to the thesis simulations."""

    category: str
    reasons: tuple[str, ...]
    seed_scheme: SeedScheme


def thesis_seed_scheme(condition: SimulationCondition) -> SeedScheme | None:
    # Returns the thesis seed scheme when a condition equals a thesis condition.
    for experiment in [PRIMARY_EXPERIMENT, STRUCTURE_EXPERIMENT, SENSITIVITY_EXPERIMENT]:
        for condition_index, thesis_condition in enumerate(experiment.conditions):
            if same_design(condition, thesis_condition):
                return experiment.seed_scheme(condition_index)

    return None


def same_design(first: SimulationCondition, second: SimulationCondition) -> bool:
    # Checks whether two conditions describe the same simulated design.
    return (
        first.stages == second.stages
        and first.action_count == second.action_count
        and first.effect_size == second.effect_size
        and first.noise_level == second.noise_level
        and first.scenario == second.scenario
        and first.missingness == second.missingness
    )


def classify_configuration(
    condition: SimulationCondition,
    sample_sizes: list[int],
    random_seed: int,
) -> CalculatorClassification:
    # Labels a configuration as a thesis rerun, a new calculation or exploratory.
    reasons = []

    if condition.effect_size not in SIMULATION_EFFECT_SIZES:
        reasons.append(
            "The treatment-signal multiplier is not one of the thesis values (0.5, 1.0, 1.5)."
        )

    if condition.noise_level not in SIMULATION_NOISE_LEVELS:
        reasons.append("The noise level is not one of the thesis values.")

    if condition.missingness not in SIMULATION_MISSINGNESS_LEVELS:
        reasons.append("The missingness is not one of the thesis values (0%, 10%, 20%).")

    for sample_size in sample_sizes:
        if sample_size < TESTED_MINIMUM_SAMPLE_SIZE or sample_size > TESTED_MAXIMUM_SAMPLE_SIZE:
            reasons.append(
                f"Sample size {sample_size} is outside the tested range "
                f"({TESTED_MINIMUM_SAMPLE_SIZE} to {TESTED_MAXIMUM_SAMPLE_SIZE})."
            )

    if reasons:
        scheme = SeedScheme(base_seed=random_seed)
        return CalculatorClassification(EXPLORATORY, tuple(reasons), scheme)

    thesis_scheme = thesis_seed_scheme(condition)

    if thesis_scheme is not None and random_seed == RANDOM_SEED:
        reason = "This design and seed are those of a thesis simulation condition."
        return CalculatorClassification(THESIS_SETTING, (reason,), thesis_scheme)

    if thesis_scheme is None:
        reason = (
            "Every setting was tested in the thesis, but not in this combination "
            "(the thesis varied one factor at a time)."
        )
    else:
        reason = "This design was tested in the thesis, but with a different random seed."

    scheme = SeedScheme(base_seed=random_seed)
    return CalculatorClassification(NEW_CALCULATION, (reason,), scheme)


def load_thesis_summary(experiment_name: str) -> pd.DataFrame:
    # Reads the summary of one rerun thesis experiment.
    path = THESIS_RESULTS_FOLDER / f"{experiment_name}_summary.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} was not found. Run scripts/reproduce_thesis_simulations.py first."
        )

    return pd.read_csv(path)

"""Repeated simulation experiments for sample-size planning.

One simulation repetition follows the thesis exactly:

1. Generate a training dataset of the chosen sample size.
2. Fit Q-learning. If a stage-treatment group has fewer than five participants,
   the repetition is recorded as a failed fit.
3. Follow the learned regime in a fixed test population of 2,000 simulated
   participants and compare it with the known optimal regime.
4. Run the value-superiority test in an independent noisy evaluation sample
   with the same size as the training sample.

Empirical power is the percentage of all repetitions, including failed fits,
in which value superiority was detected. Accuracy, value recovery and regret
are averaged over computationally valid repetitions only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from itertools import permutations

import numpy as np
import pandas as pd

from dtr_qlearn.evaluation import (
    calculate_simulation_truth,
    evaluate_simulation_policy,
    run_value_superiority_test,
)
from dtr_qlearn.settings import (
    RANDOM_SEED,
    SIMULATION_EFFECT_SIZES,
    SIMULATION_REPETITIONS,
    SIMULATION_SAMPLE_SIZES,
    SIMULATION_TEST_SIZE,
)
from dtr_qlearn.simulation import (
    check_simulation_design,
    get_simulation_actions,
    simulate_dtr_data,
    simulation_q_learning,
)
from dtr_qlearn.uncertainty import wilson_interval
from dtr_qlearn.validation import check_positive_integer

# Offsets that separate the random-number streams of training, test and power samples.
# They reproduce the seeds of the three thesis simulation experiments.
CONDITION_SEED_STEP = 100000
SAMPLE_SIZE_SEED_STEP = 100


@dataclass(frozen=True)
class SimulationCondition:
    """Settings of one simulated design.

    The defaults are the thesis primary design: two stages, four treatments,
    medium treatment signal, medium noise, linear rewards and no missingness.
    """

    stages: int = 2
    action_count: int = 4
    effect_size: str | float = "medium"
    noise_level: str | float = "medium"
    scenario: str = "linear"
    missingness: float = 0.0
    label: str = "custom"

    def __post_init__(self) -> None:
        # Rejects designs that the simulation generator does not support.
        check_simulation_design(self.stages, self.action_count)

    def possible_treatment_sequences(self) -> int:
        # Returns the number of permitted treatment sequences without repeated treatments.
        action_names = get_simulation_actions(self.action_count)
        return len(list(permutations(action_names, self.stages)))


@dataclass(frozen=True)
class SeedScheme:
    """How random seeds are derived, so that every repetition is reproducible.

    Training seed: ``base + condition_index * 100000 + sample_size * 100 + repetition``.

    Test seed: ``base + test_offset`` plus ``condition_index`` when
    ``test_seed_uses_index`` is True.

    Power seed: ``base + power_offset + condition_index * 100000 + sample_size * 100 + repetition``.
    """

    base_seed: int = RANDOM_SEED
    condition_index: int = 0
    test_offset: int = 10000
    test_seed_uses_index: bool = True
    power_offset: int = 500000

    def training_seed(self, sample_size: int, repetition: int) -> int:
        # Returns the seed of one training dataset.
        return (
            self.base_seed
            + self.condition_index * CONDITION_SEED_STEP
            + sample_size * SAMPLE_SIZE_SEED_STEP
            + repetition
        )

    def test_seed(self) -> int:
        # Returns the seed of the fixed test population.
        seed = self.base_seed + self.test_offset

        if self.test_seed_uses_index:
            seed = seed + self.condition_index

        return seed

    def power_seed(self, sample_size: int, repetition: int) -> int:
        # Returns the seed of one noisy evaluation sample.
        return (
            self.base_seed
            + self.power_offset
            + self.condition_index * CONDITION_SEED_STEP
            + sample_size * SAMPLE_SIZE_SEED_STEP
            + repetition
        )


@dataclass
class TestPopulation:
    """A fixed simulated test population and its known optimal regime."""

    __test__ = False

    condition: SimulationCondition
    model_data: pd.DataFrame
    truth: pd.DataFrame


def make_test_population(
    condition: SimulationCondition,
    seed_scheme: SeedScheme | None = None,
    test_size: int = SIMULATION_TEST_SIZE,
) -> TestPopulation:
    # Generates the fixed test population and calculates its known optimal regime.
    if seed_scheme is None:
        seed_scheme = SeedScheme()

    test_data, test_complete = simulate_dtr_data(
        test_size,
        stages=condition.stages,
        action_count=condition.action_count,
        effect_size=condition.effect_size,
        noise_level=condition.noise_level,
        scenario=condition.scenario,
        missingness=condition.missingness,
        random_seed=seed_scheme.test_seed(),
    )

    truth = calculate_simulation_truth(
        test_complete,
        stages=condition.stages,
        action_count=condition.action_count,
        effect_size=condition.effect_size,
        scenario=condition.scenario,
    )

    return TestPopulation(condition, test_data, truth)


def run_simulation_repetition(
    condition: SimulationCondition,
    sample_size: int,
    repetition: int,
    test_population: TestPopulation,
    seed_scheme: SeedScheme | None = None,
) -> dict[str, object]:
    # Runs one training, fitting, evaluation and power-test repetition.
    """Run one simulation repetition and return one result row."""
    if seed_scheme is None:
        seed_scheme = SeedScheme()

    sample_size = check_positive_integer(sample_size, "sample_size")

    training_data, _ = simulate_dtr_data(
        sample_size,
        stages=condition.stages,
        action_count=condition.action_count,
        effect_size=condition.effect_size,
        noise_level=condition.noise_level,
        scenario=condition.scenario,
        missingness=condition.missingness,
        random_seed=seed_scheme.training_seed(sample_size, repetition),
    )

    model = simulation_q_learning(condition.action_count, stages=condition.stages)
    fit_result = model.fit_or_report(training_data)

    result_row: dict[str, object] = {
        "label": condition.label,
        "sample_size": sample_size,
        "repetition": repetition,
        "stages": condition.stages,
        "action_count": condition.action_count,
        "effect_size": condition.effect_size,
        "noise_level": condition.noise_level,
        "scenario": condition.scenario,
        "missingness": condition.missingness,
        "minimum_action_count": fit_result.minimum_action_count,
        "computationally_valid_fit": fit_result.computationally_valid_fit,
        "power_evaluation_participants": sample_size,
        "value_superiority_detected": False,
    }

    if not fit_result.computationally_valid_fit:
        return result_row

    summary, evaluation = evaluate_simulation_policy(
        model,
        test_population.model_data,
        test_population.truth,
        effect_size=condition.effect_size,
        scenario=condition.scenario,
    )
    result_row.update(summary)

    superiority = run_value_superiority_test(
        evaluation,
        sample_size=sample_size,
        stages=condition.stages,
        noise_level=condition.noise_level,
        random_seed=seed_scheme.power_seed(sample_size, repetition),
    )
    result_row.update(asdict(superiority))

    return result_row


def run_simulation_experiment(
    condition: SimulationCondition,
    sample_sizes: Sequence[int] = tuple(SIMULATION_SAMPLE_SIZES),
    repetitions: int = SIMULATION_REPETITIONS,
    seed_scheme: SeedScheme | None = None,
    test_size: int = SIMULATION_TEST_SIZE,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    # Runs repeated simulations for every sample size of one design.
    """Run the thesis simulation procedure for one design and several sample sizes.

    Parameters
    ----------
    condition:
        The simulated design.
    sample_sizes:
        Training sample sizes. Each must be at most ``test_size``, because the
        power test draws its evaluation sample from the test population.
    repetitions:
        Repetitions per sample size. The thesis used 100.
    seed_scheme:
        Seed rules. The default uses the offsets of the thesis primary
        experiment with condition index 0 and base seed 2026.
    test_size:
        Size of the fixed test population. The thesis used 2,000.
    progress:
        Optional callback called with (finished repetitions, total repetitions).

    Returns
    -------
    pandas.DataFrame
        One row per repetition.
    """
    if seed_scheme is None:
        seed_scheme = SeedScheme()

    repetitions = check_positive_integer(repetitions, "repetitions")
    test_size = check_positive_integer(test_size, "test_size")

    if len(sample_sizes) == 0:
        raise ValueError("At least one sample size is needed.")

    for sample_size in sample_sizes:
        check_positive_integer(sample_size, "sample_size", minimum=2)

        if sample_size > test_size:
            raise ValueError(
                f"Sample size {sample_size} is larger than the test population ({test_size})."
            )

    test_population = make_test_population(condition, seed_scheme, test_size)
    total = len(sample_sizes) * repetitions
    finished = 0
    rows = []

    for sample_size in sample_sizes:
        for repetition in range(1, repetitions + 1):
            row = run_simulation_repetition(
                condition,
                sample_size,
                repetition,
                test_population,
                seed_scheme,
            )
            rows.append(row)
            finished += 1

            if progress is not None:
                progress(finished, total)

    return pd.DataFrame(rows)


def summarize_simulation_repetitions(
    results: pd.DataFrame,
    group_columns: Sequence[str] = ("sample_size",),
) -> pd.DataFrame:
    # Summarises repeated simulation results in the same way as the thesis.
    """Summarise repetitions per group, following the thesis definitions.

    Means and 2.5th to 97.5th percentile ranges use computationally valid
    repetitions only. Empirical power uses all attempts as the denominator,
    so a failed fit counts as "not detected". Its interval is a 95% Wilson
    interval.
    """
    group_columns = list(group_columns)
    data = results.copy()
    stage_columns = sorted(
        column
        for column in data.columns
        if column.startswith("stage_") and column.endswith("_accuracy")
    )

    metric_columns = [
        "exact_sequence_accuracy",
        "normalized_value_recovery_percentage",
        "regret",
        "learned_policy_value",
        "optimal_policy_value",
        "random_policy_value",
    ]
    metric_columns.extend(stage_columns)

    for column in metric_columns:
        if column not in data.columns:
            data[column] = np.nan

    rows = []

    for group_values, group_data in data.groupby(group_columns, sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        row: dict[str, object] = dict(zip(group_columns, group_values, strict=True))
        attempts = len(group_data)
        valid_fits = int(group_data["computationally_valid_fit"].sum())
        detections = int(group_data["value_superiority_detected"].astype(bool).sum())

        row["attempts"] = attempts
        row["computationally_valid_fits"] = valid_fits
        row["failed_fits"] = attempts - valid_fits
        row["valid_fit_percentage"] = valid_fits / attempts * 100

        for column in metric_columns:
            values = pd.to_numeric(group_data[column], errors="coerce").dropna()
            name = _summary_name(column)
            row[f"{name}_mean"] = values.mean()
            row[f"{name}_lower"] = values.quantile(0.025)
            row[f"{name}_upper"] = values.quantile(0.975)

        power_lower, power_upper = wilson_interval(detections, attempts)
        row["value_superiority_detections"] = detections
        row["empirical_power"] = detections / attempts * 100
        row["empirical_power_lower"] = power_lower
        row["empirical_power_upper"] = power_upper
        rows.append(row)

    return pd.DataFrame(rows)


def _summary_name(column: str) -> str:
    # Shortens long metric names for summary columns.
    if column == "normalized_value_recovery_percentage":
        return "normalized_value_recovery"

    return column


@dataclass(frozen=True)
class ThesisExperiment:
    """One of the three simulation experiments reported in the thesis."""

    name: str
    sample_sizes: tuple[int, ...]
    conditions: tuple[SimulationCondition, ...]
    test_offset: int
    test_seed_uses_index: bool
    power_offset: int
    group_columns: tuple[str, ...] = field(default=("label", "sample_size"))

    def seed_scheme(self, condition_index: int) -> SeedScheme:
        # Returns the seed scheme that the thesis used for one condition.
        return SeedScheme(
            base_seed=RANDOM_SEED,
            condition_index=condition_index,
            test_offset=self.test_offset,
            test_seed_uses_index=self.test_seed_uses_index,
            power_offset=self.power_offset,
        )


PRIMARY_EXPERIMENT = ThesisExperiment(
    name="primary",
    sample_sizes=tuple(SIMULATION_SAMPLE_SIZES),
    conditions=tuple(
        SimulationCondition(effect_size=effect_size, label=effect_size)
        for effect_size in SIMULATION_EFFECT_SIZES
    ),
    test_offset=10000,
    test_seed_uses_index=True,
    power_offset=500000,
)

STRUCTURE_EXPERIMENT = ThesisExperiment(
    name="structure",
    sample_sizes=(100, 263, 600),
    conditions=(
        SimulationCondition(stages=2, action_count=2, label="2_stages_2_treatments"),
        SimulationCondition(stages=2, action_count=3, label="2_stages_3_treatments"),
        SimulationCondition(stages=2, action_count=4, label="2_stages_4_treatments"),
        SimulationCondition(stages=3, action_count=3, label="3_stages_3_treatments"),
        SimulationCondition(stages=3, action_count=4, label="3_stages_4_treatments"),
        SimulationCondition(stages=4, action_count=4, label="4_stages_4_treatments"),
    ),
    test_offset=20000,
    test_seed_uses_index=True,
    power_offset=700000,
)

SENSITIVITY_EXPERIMENT = ThesisExperiment(
    name="sensitivity",
    sample_sizes=(100, 263, 600),
    conditions=(
        SimulationCondition(label="baseline"),
        SimulationCondition(noise_level="low", label="low_noise"),
        SimulationCondition(noise_level="high", label="high_noise"),
        SimulationCondition(missingness=0.10, label="10_percent_missingness"),
        SimulationCondition(missingness=0.20, label="20_percent_missingness"),
        SimulationCondition(scenario="nonlinear", label="nonlinear_reward"),
    ),
    test_offset=30000,
    test_seed_uses_index=False,
    power_offset=900000,
)

THESIS_EXPERIMENTS = {
    "primary": PRIMARY_EXPERIMENT,
    "structure": STRUCTURE_EXPERIMENT,
    "sensitivity": SENSITIVITY_EXPERIMENT,
}


def run_thesis_experiment(
    experiment: ThesisExperiment,
    repetitions: int = SIMULATION_REPETITIONS,
    progress: Callable[[str, int, int], None] | None = None,
) -> pd.DataFrame:
    # Reruns one thesis simulation experiment with its original seeds.
    """Rerun a thesis simulation experiment and return all repetition rows.

    With ``repetitions=100`` the seeds are those of the original notebook, so
    the results reproduce the thesis simulation tables.
    """
    tables = []

    for condition_index, condition in enumerate(experiment.conditions):
        if progress is not None:
            progress(condition.label, condition_index + 1, len(experiment.conditions))

        results = run_simulation_experiment(
            condition,
            sample_sizes=experiment.sample_sizes,
            repetitions=repetitions,
            seed_scheme=experiment.seed_scheme(condition_index),
        )
        results["possible_treatment_sequences"] = condition.possible_treatment_sequences()
        tables.append(results)

    return pd.concat(tables, ignore_index=True)

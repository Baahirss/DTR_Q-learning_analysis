"""Synthetic data generator from the thesis simulation study.

The generator produces multi-stage treatment data with a known optimal treatment
sequence, so that a learned regime can be compared with the truth. Five
baseline state variables are drawn from independent standard normal
distributions. Treatments are randomly assigned as sequences without
replacement, so the same treatment never appears twice for one participant.

Expected rewards are programmed in :func:`simulation_expected_rewards`.
Q-learning only sees the noisy observed rewards. The expected rewards are kept
separately and are used only to calculate the truth and to evaluate policies.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dtr_qlearn.q_learning import QLearning
from dtr_qlearn.settings import (
    MAXIMUM_ACTIONS,
    MAXIMUM_STAGES,
    MINIMUM_ACTION_SIZE,
    MINIMUM_ACTIONS,
    MINIMUM_STAGES,
    RANDOM_SEED,
    SIMULATION_ACTIONS,
    SIMULATION_EFFECT_SIZES,
    SIMULATION_NOISE_LEVELS,
    SIMULATION_SCENARIOS,
    SIMULATION_STATE_VARIABLES,
)
from dtr_qlearn.validation import check_positive_integer, check_probability

# Stage-specific treatment adjustments, multiplied by (stage - 1).
STAGE_ADJUSTMENTS = np.array([0.08, -0.05, 0.06, -0.04])


def get_simulation_actions(action_count: int) -> list[str]:
    # Returns the names of the first action_count simulated treatments.
    action_count = check_positive_integer(action_count, "action_count")

    if action_count < MINIMUM_ACTIONS or action_count > MAXIMUM_ACTIONS:
        raise ValueError(
            f"The number of treatments must be between {MINIMUM_ACTIONS} and {MAXIMUM_ACTIONS}."
        )

    return SIMULATION_ACTIONS[:action_count]


def simulation_model_variables(action_count: int) -> tuple[list[str], list[str]]:
    # Returns the numeric and categorical state variables used by the simulated Q-models.
    """Return the state variables that Q-learning uses for simulated data.

    The numeric variables are the five baseline variables, the previous
    observed reward and one indicator per treatment showing whether it was
    received earlier. The categorical variable is the previous treatment.
    """
    action_names = get_simulation_actions(action_count)
    numeric_variables = list(SIMULATION_STATE_VARIABLES)
    numeric_variables.append("previous_reward")

    for action in action_names:
        numeric_variables.append(f"received_{action}")

    categorical_variables = ["previous_action"]
    return numeric_variables, categorical_variables


def resolve_effect_size(effect_size: str | float) -> float:
    # Converts a treatment-signal label or multiplier into a multiplier.
    """Return the treatment-signal multiplier.

    The labels ``"small"``, ``"medium"`` and ``"large"`` are the thesis
    settings (0.5, 1.0 and 1.5). A positive number may also be given, but
    values other than the thesis settings were not validated in the thesis.
    """
    if isinstance(effect_size, str):
        if effect_size not in SIMULATION_EFFECT_SIZES:
            raise ValueError(
                f"Unknown effect size: {effect_size}. "
                f"Use one of {list(SIMULATION_EFFECT_SIZES)} or a positive number."
            )

        return SIMULATION_EFFECT_SIZES[effect_size]

    multiplier = float(effect_size)

    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("A numeric effect size must be a positive, finite number.")

    return multiplier


def resolve_noise_level(noise_level: str | float) -> float:
    # Converts a noise label or standard deviation into a standard deviation.
    if isinstance(noise_level, str):
        if noise_level not in SIMULATION_NOISE_LEVELS:
            raise ValueError(
                f"Unknown noise level: {noise_level}. "
                f"Use one of {list(SIMULATION_NOISE_LEVELS)} or a positive number."
            )

        return SIMULATION_NOISE_LEVELS[noise_level]

    standard_deviation = float(noise_level)

    if not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError("A numeric noise level must be a positive, finite number.")

    return standard_deviation


def _simulation_values(data: pd.DataFrame, variable: str) -> np.ndarray:
    # Returns complete values before simulated missingness when they are available.
    true_column = f"true_{variable}"

    if true_column in data.columns:
        return data[true_column].to_numpy()

    return data[variable].to_numpy()


def simulation_expected_rewards(
    data: pd.DataFrame,
    stage: int,
    action_names: Sequence[str],
    previous_reward: float | np.ndarray | pd.Series,
    effect_size: str | float,
    scenario: str,
) -> np.ndarray:
    # Calculates the expected reward of every available treatment for every row.
    """Return the programmed expected reward of each treatment.

    The expected reward is a common part plus a treatment-specific part:

    ``common = 0.25 x1 - 0.15 x2 + 0.10 x3 + 0.05 (stage - 1)``

    ``treatment part = effect multiplier * (treatment score + stage adjustment)``

    The treatment scores depend on the baseline variables and on
    ``tanh(previous reward / 2)``, so the optimal next treatment can depend on
    the response to the previous treatment. The ``"nonlinear"`` scenario adds
    sine, cosine, interaction, squared and threshold terms.

    Returns
    -------
    numpy.ndarray
        Array of shape (rows, treatments).
    """
    x1, x2, x3, x4, x5 = [
        _simulation_values(data, variable) for variable in SIMULATION_STATE_VARIABLES
    ]

    previous_reward = np.asarray(previous_reward, dtype=float)

    if previous_reward.ndim == 0:
        previous_reward = np.repeat(previous_reward, len(data))

    response = np.tanh(previous_reward / 2)
    common_reward = 0.25 * x1 - 0.15 * x2 + 0.10 * x3 + 0.05 * (stage - 1)

    treatment_scores = np.column_stack(
        [
            0.30 + 0.80 * x1 - 0.40 * x2 + 0.20 * x3 + 0.45 * response,
            0.20 - 0.50 * x1 + 0.70 * x2 - 0.20 * x3 + 0.30 * x4 - 0.55 * response,
            0.10 + 0.10 * x1 - 0.30 * x2 + 0.80 * x3 - 0.50 * x4 + 0.20 * x5 - 0.35 * response,
            -0.20 * x1 + 0.10 * x2 - 0.40 * x3 + 0.70 * x4 + 0.60 * x5 - 0.20 * response,
        ]
    )

    stage_adjustments = STAGE_ADJUSTMENTS * (stage - 1)

    if scenario == "nonlinear":
        nonlinear_scores = np.column_stack(
            [
                0.50 * np.sin(x1) + 0.20 * x2**2,
                0.40 * np.cos(x2) + 0.25 * x3 * x4,
                0.50 * np.tanh(x3 - x1) + 0.30 * (x5 > 0),
                0.40 * np.sin(x4 * x5) + 0.20 * x1 * x2,
            ]
        )
        treatment_scores += nonlinear_scores
    elif scenario != "linear":
        raise ValueError(f"Unknown simulation scenario: {scenario}. Use {SIMULATION_SCENARIOS}.")

    action_count = len(action_names)
    multiplier = resolve_effect_size(effect_size)

    return common_reward[:, None] + multiplier * (
        treatment_scores[:, :action_count] + stage_adjustments[:action_count]
    )


def check_simulation_design(stages: int, action_count: int) -> None:
    # Checks that the number of stages and treatments is supported by the generator.
    stages = check_positive_integer(stages, "stages")
    get_simulation_actions(action_count)

    if stages < MINIMUM_STAGES or stages > MAXIMUM_STAGES:
        raise ValueError(
            f"The number of stages must be between {MINIMUM_STAGES} and {MAXIMUM_STAGES}."
        )

    if stages > action_count:
        raise ValueError("The number of stages cannot exceed the number of treatments.")


def simulate_dtr_data(
    sample_size: int,
    stages: int = 2,
    action_count: int = 4,
    effect_size: str | float = "medium",
    noise_level: str | float = "medium",
    scenario: str = "linear",
    missingness: float = 0.0,
    random_seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Generates one reproducible simulated multi-stage treatment dataset.
    """Generate one simulated dynamic-treatment-regime dataset.

    Parameters
    ----------
    sample_size:
        Number of simulated participants.
    stages:
        Number of treatment stages, from 2 to 4. It cannot exceed
        ``action_count`` because treatments are never repeated.
    action_count:
        Number of possible treatments, from 2 to 4.
    effect_size:
        Treatment-signal multiplier: ``"small"`` (0.5), ``"medium"`` (1.0),
        ``"large"`` (1.5) or a positive number.
    noise_level:
        Standard deviation of the reward noise: ``"low"`` (1.5),
        ``"medium"`` (2.5), ``"high"`` (4.0) or a positive number.
    scenario:
        ``"linear"`` or ``"nonlinear"`` expected-reward functions.
    missingness:
        Probability that each baseline state value is set to missing in the
        model data. The complete values are kept in the ``true_`` columns.
    random_seed:
        Seed for NumPy's random generator. The same seed gives the same data.

    Returns
    -------
    tuple of pandas.DataFrame
        ``(model_data, complete_data)``. Both have one row per participant and
        stage. ``model_data`` is what Q-learning may use. ``complete_data`` has
        no missing baseline values and is used to calculate the truth.
    """
    sample_size = check_positive_integer(sample_size, "sample_size")
    check_simulation_design(stages, action_count)
    resolve_effect_size(effect_size)
    noise_standard_deviation = resolve_noise_level(noise_level)
    missingness = check_probability(missingness, "missingness")

    if scenario not in SIMULATION_SCENARIOS:
        raise ValueError(f"Unknown simulation scenario: {scenario}. Use {SIMULATION_SCENARIOS}.")

    generator = np.random.default_rng(random_seed)
    action_names = get_simulation_actions(action_count)
    patient_ids = np.arange(1, sample_size + 1)

    complete_baseline = pd.DataFrame(
        {
            f"true_{variable}": generator.normal(size=sample_size)
            for variable in SIMULATION_STATE_VARIABLES
        }
    )

    for variable in SIMULATION_STATE_VARIABLES:
        complete_baseline[variable] = complete_baseline[f"true_{variable}"]

    complete_baseline.insert(0, "patient_id", patient_ids)
    model_baseline = complete_baseline.copy()

    for variable in SIMULATION_STATE_VARIABLES:
        missing_rows = generator.random(sample_size) < missingness
        model_baseline.loc[missing_rows, variable] = np.nan

    assigned_sequences = np.array(
        [generator.permutation(action_names)[:stages] for _ in range(sample_size)]
    )

    action_index_map = {action: index for index, action in enumerate(action_names)}
    previous_reward = np.zeros(sample_size)
    previous_action = np.repeat("none", sample_size)
    received_treatments = np.zeros((sample_size, action_count), dtype=int)
    model_stage_tables = []
    complete_stage_tables = []

    for stage in range(1, stages + 1):
        model_stage = model_baseline.copy()
        complete_stage = complete_baseline.copy()

        for stage_data in [model_stage, complete_stage]:
            stage_data["stage"] = stage
            stage_data["previous_reward"] = previous_reward
            stage_data["previous_action"] = previous_action

            for action_index, action in enumerate(action_names):
                stage_data[f"received_{action}"] = received_treatments[:, action_index]

        expected_rewards = simulation_expected_rewards(
            complete_stage,
            stage,
            action_names,
            previous_reward,
            effect_size,
            scenario,
        )

        assigned_actions = assigned_sequences[:, stage - 1]
        assigned_indices = pd.Series(assigned_actions).map(action_index_map).to_numpy()
        expected_reward = expected_rewards[np.arange(sample_size), assigned_indices]

        observed_reward = expected_reward + generator.normal(
            scale=noise_standard_deviation,
            size=sample_size,
        )

        for stage_data in [model_stage, complete_stage]:
            stage_data["action"] = assigned_actions
            stage_data["expected_reward"] = expected_reward
            stage_data["reward"] = observed_reward

        model_stage_tables.append(model_stage)
        complete_stage_tables.append(complete_stage)

        previous_reward = observed_reward
        previous_action = assigned_actions
        received_treatments[np.arange(sample_size), assigned_indices] = 1

    model_data = pd.concat(model_stage_tables, ignore_index=True)
    complete_data = pd.concat(complete_stage_tables, ignore_index=True)

    return model_data, complete_data


def simulation_q_learning(
    action_count: int,
    stages: int | None = None,
    minimum_action_size: int = MINIMUM_ACTION_SIZE,
) -> QLearning:
    # Creates a Q-learning model configured exactly as in the thesis simulations.
    """Return an unfitted :class:`QLearning` model with the thesis simulation settings."""
    numeric_variables, categorical_variables = simulation_model_variables(action_count)

    return QLearning(
        get_simulation_actions(action_count),
        numeric_variables,
        categorical_variables,
        stages=stages,
        minimum_action_size=minimum_action_size,
        prevent_repeated_actions=True,
    )

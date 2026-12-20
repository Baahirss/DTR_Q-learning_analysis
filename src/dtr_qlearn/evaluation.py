"""Policy evaluation measures from the thesis.

Two kinds of evaluation are provided.

Simulation evaluation compares a learned regime with the known optimal regime
of the synthetic data-generating process:

- **Stage accuracy**: percentage of participants whose learned treatment at a
  stage equals the known optimal treatment at that stage.
- **Exact sequence accuracy**: percentage of participants whose learned
  treatment equals the optimal treatment at every stage.
- **Regret**: V(d*) - V(d_hat), the expected value lost by using the learned
  regime instead of the known optimal regime.
- **Normalised value recovery**: (V(d_hat) - V(random)) / (V(d*) - V(random))
  x 100, the percentage of the available improvement over a random policy that
  the learned regime recovers.
- **Value superiority** (used for empirical power): whether a normal
  approximation 95% interval for the learned-minus-random outcome difference
  in an independent noisy sample lies entirely above zero.

Real-data evaluation has no known truth. It reports the model-predicted
policy value, either in-sample (plug-in) or out-of-fold (cross-fitted).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from dtr_qlearn.q_learning import QLearning
from dtr_qlearn.settings import CROSS_FIT_FOLDS, NORMAL_95_CRITICAL_VALUE, RANDOM_SEED
from dtr_qlearn.simulation import (
    check_simulation_design,
    get_simulation_actions,
    resolve_noise_level,
    simulation_expected_rewards,
)
from dtr_qlearn.validation import (
    DTRDataError,
    check_positive_integer,
    check_required_columns,
)

# Tolerance used in the thesis to avoid dividing by a value close to zero.
DIVISION_TOLERANCE = 0.000001


def calculate_simulation_truth(
    complete_data: pd.DataFrame,
    stages: int,
    action_count: int,
    effect_size: str | float,
    scenario: str,
) -> pd.DataFrame:
    # Calculates the known optimal expected-response treatment sequence for each participant.
    """Return the optimal treatment sequence and its value for each participant.

    Every permitted treatment sequence (no repeated treatments) is followed
    along the expected-response path, and the sequence with the highest total
    expected reward is the optimal sequence. The random-policy value is the
    average total expected reward across all permitted sequences.

    The optimal sequence is optimal along the expected response path. It is
    not the optimal stochastic policy for every possible noisy intermediate
    response, as stated in the thesis.

    Returns
    -------
    pandas.DataFrame
        Columns ``patient_id``, ``optimal_value``, ``random_policy_value`` and
        ``optimal_action_stage_<k>`` for every stage.
    """
    check_simulation_design(stages, action_count)
    check_required_columns(complete_data, ["patient_id", "stage"], name="complete_data")
    action_names = get_simulation_actions(action_count)
    possible_sequences = list(permutations(action_names, stages))

    baseline = complete_data[complete_data["stage"].eq(1)]
    baseline = baseline.sort_values("patient_id").reset_index(drop=True)
    sequence_values = np.zeros((len(possible_sequences), len(baseline)))

    for sequence_index, sequence in enumerate(possible_sequences):
        previous_reward: np.ndarray = np.zeros(len(baseline))
        total_value: np.ndarray = np.zeros(len(baseline))

        for stage, action in enumerate(sequence, start=1):
            expected_rewards = simulation_expected_rewards(
                baseline,
                stage,
                action_names,
                previous_reward,
                effect_size,
                scenario,
            )
            previous_reward = expected_rewards[:, action_names.index(action)]
            total_value += previous_reward

        sequence_values[sequence_index] = total_value

    best_sequence_index = sequence_values.argmax(axis=0)
    optimal_sequences = np.asarray(possible_sequences, dtype=object)[best_sequence_index]

    truth = pd.DataFrame(
        {
            "patient_id": baseline["patient_id"],
            "optimal_value": sequence_values.max(axis=0),
            "random_policy_value": sequence_values.mean(axis=0),
        }
    )

    for stage in range(1, stages + 1):
        truth[f"optimal_action_stage_{stage}"] = optimal_sequences[:, stage - 1]

    return truth


def evaluate_simulation_policy(
    model: QLearning,
    model_test_data: pd.DataFrame,
    truth: pd.DataFrame,
    effect_size: str | float,
    scenario: str,
) -> tuple[dict[str, float], pd.DataFrame]:
    # Follows the learned regime in a test population and compares it with the known truth.
    """Evaluate a fitted simulation model against the known optimal regime.

    The learned regime is followed stage by stage for every test participant.
    At each stage the recommended treatment is chosen from the participant's
    learned history, and the participant receives the expected (noise-free)
    reward of that treatment. Treatments already received are not eligible.

    Parameters
    ----------
    model:
        A fitted :class:`QLearning` model with simulation variables.
    model_test_data:
        Simulated test data from :func:`simulate_dtr_data`. Only Stage 1 rows
        (baseline states) are used.
    truth:
        Output of :func:`calculate_simulation_truth` for the same test data.
    effect_size, scenario:
        The settings used to generate the test data.

    Returns
    -------
    tuple
        A summary dictionary and a participant-level DataFrame.
    """
    stage_models = model.stage_models
    stages = len(stage_models)
    action_names = model.actions
    action_index_map = {action: index for index, action in enumerate(action_names)}

    history = model_test_data[model_test_data["stage"].eq(1)]
    history = history.sort_values("patient_id").reset_index(drop=True).copy()

    if len(history) != len(truth):
        raise DTRDataError("The test data and truth table contain different participants.")

    history["previous_reward"] = 0.0
    history["previous_action"] = "none"

    for action in action_names:
        history[f"received_{action}"] = 0

    learned_actions = {}
    learned_value = np.zeros(len(history))

    for stage in range(1, stages + 1):
        predictions = model.predict_stage(history, stage)
        selected_actions = predictions["recommended_action"].to_numpy()
        selected_indices = pd.Series(selected_actions).map(action_index_map).to_numpy()

        expected_rewards = simulation_expected_rewards(
            history,
            stage,
            action_names,
            history["previous_reward"],
            effect_size,
            scenario,
        )

        selected_reward = expected_rewards[np.arange(len(history)), selected_indices]

        learned_actions[stage] = selected_actions
        learned_value += selected_reward
        history["previous_reward"] = selected_reward
        history["previous_action"] = selected_actions

        for action_index, action in enumerate(action_names):
            history.loc[selected_indices == action_index, f"received_{action}"] = 1

    evaluation = truth.copy()
    evaluation["learned_value"] = learned_value

    for stage in range(1, stages + 1):
        evaluation[f"learned_action_stage_{stage}"] = learned_actions[stage]
        evaluation[f"stage_{stage}_correct"] = evaluation[f"learned_action_stage_{stage}"].eq(
            evaluation[f"optimal_action_stage_{stage}"]
        )

    correctness_columns = [f"stage_{stage}_correct" for stage in range(1, stages + 1)]
    evaluation["exact_sequence_correct"] = evaluation[correctness_columns].all(axis=1)

    optimal_value = evaluation["optimal_value"].mean()
    random_value = evaluation["random_policy_value"].mean()
    learned_policy_value = evaluation["learned_value"].mean()

    summary = {
        "test_participants": len(evaluation),
        "optimal_policy_value": optimal_value,
        "random_policy_value": random_value,
        "learned_policy_value": learned_policy_value,
        "regret": calculate_regret(optimal_value, learned_policy_value),
        "raw_value_recovery_percentage": calculate_raw_value_recovery(
            learned_policy_value, optimal_value
        ),
        "normalized_value_recovery_percentage": calculate_normalized_value_recovery(
            learned_policy_value, optimal_value, random_value
        ),
        "exact_sequence_accuracy": evaluation["exact_sequence_correct"].mean() * 100,
    }

    for stage in range(1, stages + 1):
        summary[f"stage_{stage}_accuracy"] = evaluation[f"stage_{stage}_correct"].mean() * 100

    return summary, evaluation


def calculate_regret(optimal_value: float, learned_value: float) -> float:
    # Returns the expected value lost by using the learned regime instead of the optimal regime.
    return float(optimal_value - learned_value)


def calculate_normalized_value_recovery(
    learned_value: float,
    optimal_value: float,
    random_value: float,
) -> float:
    # Returns the percentage of the improvement over a random policy that was recovered.
    """Return normalised policy-value recovery in percent.

    100% means the learned regime reached the optimal value. 0% means it
    performed like the random policy. Negative values mean it performed worse
    than the random policy. NaN is returned when the optimal and random values
    are practically equal.
    """
    value_denominator = optimal_value - random_value

    if abs(value_denominator) <= DIVISION_TOLERANCE:
        return float("nan")

    return float((learned_value - random_value) / value_denominator * 100)


def calculate_raw_value_recovery(learned_value: float, optimal_value: float) -> float:
    # Returns the learned value as a percentage of the optimal value.
    """Return V(d_hat) / V(d*) x 100.

    This quantity was calculated in the thesis code but not reported, because
    it depends on the location of the reward scale. Normalised value recovery
    is the reported measure.
    """
    if abs(optimal_value) <= DIVISION_TOLERANCE:
        return float("nan")

    return float(learned_value / optimal_value * 100)


@dataclass
class ValueSuperiorityTest:
    """Result of one learned-versus-random value comparison."""

    learned_minus_random_value: float
    value_difference_standard_error: float
    value_difference_ci_lower: float
    value_difference_ci_upper: float
    value_superiority_detected: bool


def run_value_superiority_test(
    evaluation: pd.DataFrame,
    sample_size: int,
    stages: int,
    noise_level: str | float,
    random_seed: int,
) -> ValueSuperiorityTest:
    # Tests whether the learned regime beats the random policy in one noisy evaluation sample.
    """Run the value-superiority test that defines empirical power.

    A sample of ``sample_size`` participants is drawn without replacement from
    the evaluated test population. For each participant, normal noise with
    standard deviation ``sqrt(stages) * noise SD`` is added independently to
    the learned-regime value and to the random-policy value. A normal
    approximation 95% interval is calculated for the mean difference.
    Superiority is detected when the lower limit is above zero.

    This follows the thesis exactly. The noise is added to the expected
    cumulative values rather than re-simulating each trajectory.
    """
    sample_size = check_positive_integer(sample_size, "sample_size", minimum=2)

    if sample_size > len(evaluation):
        raise ValueError(
            f"The evaluation sample ({sample_size}) cannot be larger than the test "
            f"population ({len(evaluation)})."
        )

    power_generator = np.random.default_rng(random_seed)
    sampled_index = power_generator.choice(len(evaluation), size=sample_size, replace=False)
    power_evaluation = evaluation.iloc[sampled_index]
    cumulative_noise_sd = np.sqrt(stages) * resolve_noise_level(noise_level)

    learned_outcome = power_evaluation["learned_value"].to_numpy() + power_generator.normal(
        scale=cumulative_noise_sd, size=sample_size
    )
    random_outcome = power_evaluation["random_policy_value"].to_numpy() + power_generator.normal(
        scale=cumulative_noise_sd, size=sample_size
    )

    value_difference = learned_outcome - random_outcome
    difference_mean = value_difference.mean()
    standard_error = value_difference.std(ddof=1) / np.sqrt(sample_size)
    lower = difference_mean - NORMAL_95_CRITICAL_VALUE * standard_error
    upper = difference_mean + NORMAL_95_CRITICAL_VALUE * standard_error

    return ValueSuperiorityTest(
        learned_minus_random_value=float(difference_mean),
        value_difference_standard_error=float(standard_error),
        value_difference_ci_lower=float(lower),
        value_difference_ci_upper=float(upper),
        value_superiority_detected=bool(lower > 0),
    )


def summarize_policy_value(
    first_stage_predictions: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    reward_column: str = "reward",
    estimator: str = "full_sample_plugin",
) -> dict[str, float | int | str]:
    # Compares the model-predicted policy value with the observed cumulative reward.
    """Summarise the model-predicted value of a learned regime on real data.

    The model-predicted policy value is the mean of the Stage 1
    ``recommended_value``. Because Stage 1 was fitted on the pseudo-outcome,
    this is the predicted cumulative reward under the learned regime. The
    observed value is the mean of each participant's summed observed rewards.

    These are model predictions, not outcomes observed among participants who
    followed the learned regime, so the difference is not causal evidence.
    """
    check_required_columns(first_stage_predictions, ["patient_id", "recommended_value"])
    check_required_columns(evaluation_data, ["patient_id", reward_column])

    observed_values = (
        evaluation_data.groupby("patient_id")[reward_column]
        .sum()
        .rename("observed_cumulative_reward")
        .reset_index()
    )

    value_data = first_stage_predictions[["patient_id", "recommended_value"]].merge(
        observed_values,
        on="patient_id",
        how="left",
        validate="one_to_one",
    )

    predicted_value = value_data["recommended_value"].mean()
    observed_value = value_data["observed_cumulative_reward"].mean()

    return {
        "estimator": estimator,
        "participants": len(value_data),
        "observed_average_cumulative_reward": float(observed_value),
        "model_predicted_policy_value": float(predicted_value),
        "model_predicted_value_difference": float(predicted_value - observed_value),
    }


def cross_fit_q_learning(
    model: QLearning,
    data: pd.DataFrame,
    folds: int = CROSS_FIT_FOLDS,
    random_seed: int = RANDOM_SEED,
) -> dict[str, object]:
    # Creates out-of-fold Stage 1 predictions with participant-level cross-fitting.
    """Fit the model in K-1 folds and predict the held-out fold, for every fold.

    Participants (not rows) are split into folds, so all stages of a
    participant stay in the same fold. The result is valid only when every
    fold produced a computationally valid fit.

    Returns
    -------
    dict
        ``computationally_valid_fit``, ``fold_results`` (one row per fold) and
        ``predictions`` (out-of-fold Stage 1 predictions, or None).
    """
    folds = check_positive_integer(folds, "folds", minimum=2)
    check_required_columns(data, ["patient_id", "stage"])
    patient_ids = data["patient_id"].drop_duplicates().to_numpy()

    if len(patient_ids) < folds:
        raise ValueError(f"Cross-fitting needs at least {folds} participants.")

    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_seed)
    prediction_tables = []
    fold_rows = []

    for fold, (training_index, test_index) in enumerate(splitter.split(patient_ids), start=1):
        training_ids = patient_ids[training_index]
        test_ids = patient_ids[test_index]
        training_data = data[data["patient_id"].isin(training_ids)]
        test_data = data[data["patient_id"].isin(test_ids)]

        fold_model = _copy_model(model)
        fit_result = fold_model.fit_or_report(training_data)

        fold_rows.append(
            {
                "fold": fold,
                "training_participants": len(training_ids),
                "test_participants": len(test_ids),
                "minimum_action_count": fit_result.minimum_action_count,
                "computationally_valid_fit": fit_result.computationally_valid_fit,
            }
        )

        if fit_result.computationally_valid_fit:
            test_stage_1 = test_data[test_data["stage"].eq(1)]
            fold_predictions = fold_model.predict_stage(test_stage_1, stage=1)
            fold_predictions["fold"] = fold
            prediction_tables.append(fold_predictions)

    fold_results = pd.DataFrame(fold_rows)

    if not fold_results["computationally_valid_fit"].all():
        return {
            "computationally_valid_fit": False,
            "fold_results": fold_results,
            "predictions": None,
        }

    predictions = pd.concat(prediction_tables, ignore_index=True)

    return {
        "computationally_valid_fit": True,
        "fold_results": fold_results,
        "predictions": predictions,
    }


def _copy_model(model: QLearning) -> QLearning:
    # Creates an unfitted model with the same settings.
    return QLearning(
        model.actions,
        model.numeric_variables,
        model.categorical_variables,
        stages=model.stages,
        ridge_alpha=model.ridge_alpha,
        minimum_action_size=model.minimum_action_size,
        prevent_repeated_actions=model.prevent_repeated_actions,
        eligibility_rule=model.eligibility_rule,
    )

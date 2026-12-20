"""Tests for policy evaluation, regret, value recovery and the power test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import ECOACH_ACTIONS
from reference import original_thesis_code as original
from test_q_learning import ecoach_long_data, ecoach_model

from dtr_qlearn import (
    calculate_normalized_value_recovery,
    calculate_raw_value_recovery,
    calculate_regret,
    calculate_simulation_truth,
    cross_fit_q_learning,
    evaluate_simulation_policy,
    run_value_superiority_test,
    simulate_dtr_data,
    simulation_q_learning,
    summarize_policy_value,
)


@pytest.fixture
def evaluation_setup():
    # Creates a fitted model, a test population and its known truth.
    training_data, _ = simulate_dtr_data(250, random_seed=11)
    test_data, test_complete = simulate_dtr_data(400, random_seed=12)
    truth = calculate_simulation_truth(test_complete, 2, 4, "medium", "linear")
    model = simulation_q_learning(4).fit(training_data)
    return model, test_data, truth


def test_truth_contains_optimal_sequence_without_repeats(evaluation_setup):
    # Checks that the known optimal sequence never repeats a treatment.
    _, _, truth = evaluation_setup

    assert truth["optimal_action_stage_1"].ne(truth["optimal_action_stage_2"]).all()
    assert truth["optimal_value"].ge(truth["random_policy_value"]).all()


def test_evaluation_summary_is_internally_consistent(evaluation_setup):
    # Checks the relations between the summary measures.
    model, test_data, truth = evaluation_setup
    summary, evaluation = evaluate_simulation_policy(model, test_data, truth, "medium", "linear")

    assert summary["test_participants"] == 400
    assert summary["regret"] >= 0
    assert summary["regret"] == pytest.approx(
        summary["optimal_policy_value"] - summary["learned_policy_value"]
    )
    assert 0 <= summary["exact_sequence_accuracy"] <= 100
    assert summary["exact_sequence_accuracy"] <= min(
        summary["stage_1_accuracy"], summary["stage_2_accuracy"]
    )
    assert evaluation["learned_value"].le(evaluation["optimal_value"] + 1e-9).all()


def test_evaluation_matches_original_thesis_code():
    # Regression test: every summary measure equals the original notebook evaluation.
    for stages, action_count, scenario in [(2, 4, "linear"), (3, 4, "nonlinear"), (2, 3, "linear")]:
        training_data, _ = simulate_dtr_data(
            200, stages, action_count, "large", "medium", scenario, 0.1, 31
        )
        test_data, test_complete = simulate_dtr_data(
            300, stages, action_count, "large", "medium", scenario, 0.0, 32
        )
        original_truth = original.calculate_simulation_truth(
            test_complete, stages, action_count, "large", scenario
        )
        package_truth = calculate_simulation_truth(
            test_complete, stages, action_count, "large", scenario
        )
        assert package_truth.equals(original_truth)

        original_fit = original.fit_simulation_qlearning(training_data, stages, action_count)
        original_summary, original_evaluation = original.evaluate_simulation_policy(
            original_fit, test_data, original_truth, stages, action_count, "large", scenario
        )

        model = simulation_q_learning(action_count, stages=stages).fit(training_data)
        package_summary, package_evaluation = evaluate_simulation_policy(
            model, test_data, package_truth, "large", scenario
        )

        for key, value in original_summary.iloc[0].items():
            assert package_summary[key] == pytest.approx(value, nan_ok=True), key

        assert np.allclose(
            original_evaluation["learned_value"], package_evaluation["learned_value"]
        )


@pytest.mark.parametrize(
    ("learned", "optimal", "random", "expected"),
    [
        (2.0, 2.0, 1.0, 100.0),
        (1.0, 2.0, 1.0, 0.0),
        (1.5, 2.0, 1.0, 50.0),
        (0.5, 2.0, 1.0, -50.0),
    ],
)
def test_normalized_value_recovery_formula(learned, optimal, random, expected):
    # Checks the thesis formula for normalised value recovery.
    assert calculate_normalized_value_recovery(learned, optimal, random) == pytest.approx(expected)


def test_value_recovery_is_undefined_when_optimal_equals_random():
    # Checks that division by a near-zero denominator returns NaN.
    assert np.isnan(calculate_normalized_value_recovery(1.0, 1.0, 1.0))
    assert np.isnan(calculate_raw_value_recovery(1.0, 0.0))


def test_regret_formula():
    # Checks that regret is optimal value minus learned value.
    assert calculate_regret(3.0, 2.25) == pytest.approx(0.75)
    assert calculate_regret(3.0, 3.0) == 0


def test_value_superiority_matches_original_procedure(evaluation_setup):
    # Regression test: the power test repeats the original notebook calculation.
    model, test_data, truth = evaluation_setup
    _, evaluation = evaluate_simulation_policy(model, test_data, truth, "medium", "linear")
    result = run_value_superiority_test(
        evaluation, 263, stages=2, noise_level="medium", random_seed=99
    )

    generator = np.random.default_rng(99)
    sampled_index = generator.choice(len(evaluation), size=263, replace=False)
    sampled = evaluation.iloc[sampled_index]
    noise_sd = np.sqrt(2) * 2.5
    learned = sampled["learned_value"].to_numpy() + generator.normal(scale=noise_sd, size=263)
    random = sampled["random_policy_value"].to_numpy() + generator.normal(scale=noise_sd, size=263)
    difference = learned - random
    lower = difference.mean() - 1.96 * difference.std(ddof=1) / np.sqrt(263)

    assert result.learned_minus_random_value == pytest.approx(difference.mean())
    assert result.value_difference_ci_lower == pytest.approx(lower)
    assert result.value_superiority_detected == (lower > 0)


def test_value_superiority_rejects_sample_larger_than_population(evaluation_setup):
    # Checks that the evaluation sample cannot exceed the test population.
    model, test_data, truth = evaluation_setup
    _, evaluation = evaluate_simulation_policy(model, test_data, truth, "medium", "linear")

    with pytest.raises(ValueError, match="larger"):
        run_value_superiority_test(evaluation, 401, stages=2, noise_level="medium", random_seed=1)


def test_evaluation_rejects_mismatched_truth(evaluation_setup):
    # Checks that the test data and truth must describe the same participants.
    model, test_data, truth = evaluation_setup

    with pytest.raises(ValueError, match="different participants"):
        evaluate_simulation_policy(model, test_data, truth.iloc[:10], "medium", "linear")


def test_policy_value_summary_matches_original(ecoach_shaped_data):
    # Regression test: model-predicted value equals the original real-data summary.
    original_result = original.fit_qlearning(ecoach_shaped_data, ecoach_shaped_data)
    original_summary = original.summarize_policy_value(
        original_result["policy"], ecoach_shaped_data
    )

    long_data = ecoach_long_data(ecoach_shaped_data)
    model = ecoach_model().fit(long_data)
    stage_1 = model.predict_stage(long_data[long_data["stage"].eq(1)], 1)
    package_summary = summarize_policy_value(stage_1, long_data)

    for key in [
        "observed_average_cumulative_reward",
        "model_predicted_policy_value",
        "model_predicted_value_difference",
    ]:
        assert package_summary[key] == pytest.approx(original_summary[key])


def test_cross_fitting_matches_original(ecoach_shaped_data):
    # Regression test: participant-level five-fold cross-fitting equals the original.
    original_result = original.cross_fit_qlearning(ecoach_shaped_data, random_seed=2026)
    long_data = ecoach_long_data(ecoach_shaped_data)
    package_result = cross_fit_q_learning(ecoach_model(), long_data, folds=5, random_seed=2026)

    assert (
        original_result["computationally_valid_fit"] == package_result["computationally_valid_fit"]
    )
    assert original_result["fold_results"]["computationally_valid_fit"].tolist() == (
        package_result["fold_results"]["computationally_valid_fit"].tolist()
    )

    if original_result["computationally_valid_fit"]:
        original_policy = original_result["policy"].set_index("patient_id")
        package_policy = package_result["predictions"].set_index("patient_id")
        package_policy = package_policy.loc[original_policy.index]

        assert package_policy["recommended_action"].tolist() == (
            original_policy["recommended_stage_1_action"].tolist()
        )
        assert np.allclose(
            package_policy["recommended_value"], original_policy["recommended_stage_1_value"]
        )


def test_cross_fitting_reports_small_folds_as_invalid():
    # Checks that cross-fitting fails safely when folds are too small.
    model_data, _ = simulate_dtr_data(30, random_seed=3)
    result = cross_fit_q_learning(simulation_q_learning(4), model_data, folds=5)

    assert not result["computationally_valid_fit"]
    assert result["predictions"] is None


def test_cross_fitting_needs_enough_participants():
    # Checks the error when there are fewer participants than folds.
    model_data, _ = simulate_dtr_data(3, random_seed=3)

    with pytest.raises(ValueError, match="at least 5"):
        cross_fit_q_learning(simulation_q_learning(4), model_data, folds=5)


def test_ecoach_actions_fixture_is_complete():
    # Checks that the synthetic real-data fixture uses the four thesis modules.
    assert set(ECOACH_ACTIONS) == set(original.actions)
    assert isinstance(pd.DataFrame(), pd.DataFrame)

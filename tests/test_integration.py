"""End-to-end tests of the full simulation pipeline."""

from __future__ import annotations

import pandas as pd
import pytest
from reference import original_thesis_code as original

import dtr_qlearn
from dtr_qlearn import (
    PRIMARY_EXPERIMENT,
    SENSITIVITY_EXPERIMENT,
    STRUCTURE_EXPERIMENT,
    SeedScheme,
    SimulationCondition,
    calculate_simulation_truth,
    evaluate_simulation_policy,
    run_simulation_experiment,
    simulate_dtr_data,
    simulation_q_learning,
    summarize_simulation_repetitions,
)


def test_full_pipeline_runs_without_study_data():
    # Generates data, fits the model, recommends treatments and evaluates the regime.
    training_data, _ = simulate_dtr_data(263, random_seed=2026)
    test_data, test_complete = simulate_dtr_data(500, random_seed=2027)
    truth = calculate_simulation_truth(test_complete, 2, 4, "medium", "linear")

    model = simulation_q_learning(4).fit(training_data)
    recommendations = model.predict(training_data)
    summary, _ = evaluate_simulation_policy(model, test_data, truth, "medium", "linear")

    assert recommendations["recommended_action"].isin(model.actions).all()
    assert 0 <= summary["exact_sequence_accuracy"] <= 100
    assert summary["regret"] >= 0


def test_small_experiment_and_summary():
    # Runs a small repeated experiment and checks the summary table.
    condition = SimulationCondition(effect_size="large")
    results = run_simulation_experiment(
        condition, sample_sizes=[30, 150], repetitions=3, test_size=300
    )
    summary = summarize_simulation_repetitions(results)

    assert len(results) == 6
    assert summary["sample_size"].tolist() == [30, 150]
    assert summary["attempts"].eq(3).all()
    assert summary["empirical_power"].between(0, 100).all()
    assert (summary["empirical_power_lower"] <= summary["empirical_power"]).all()
    assert (summary["empirical_power"] <= summary["empirical_power_upper"]).all()


def test_failed_fits_count_as_not_detected_for_power():
    # Checks the thesis rule that failed fits are included in the power denominator.
    condition = SimulationCondition()
    results = run_simulation_experiment(condition, sample_sizes=[12], repetitions=4, test_size=200)
    summary = summarize_simulation_repetitions(results)

    assert summary["failed_fits"].iloc[0] > 0
    assert summary["empirical_power"].iloc[0] <= summary["valid_fit_percentage"].iloc[0]


def test_experiment_is_reproducible():
    # Checks that the same seed scheme gives identical results.
    condition = SimulationCondition(stages=2, action_count=3)
    first = run_simulation_experiment(condition, sample_sizes=[80], repetitions=2, test_size=200)
    second = run_simulation_experiment(condition, sample_sizes=[80], repetitions=2, test_size=200)

    pd.testing.assert_frame_equal(first, second)


def test_experiment_rejects_sample_larger_than_test_population():
    # Checks that the power sample can always be drawn.
    with pytest.raises(ValueError, match="larger than the test population"):
        run_simulation_experiment(
            SimulationCondition(), sample_sizes=[500], repetitions=1, test_size=200
        )


def test_condition_rejects_unsupported_design():
    # Checks that the design must be supported by the generator.
    with pytest.raises(ValueError, match="cannot exceed"):
        SimulationCondition(stages=4, action_count=3)


def test_seed_scheme_reproduces_thesis_seed_formulas():
    # Checks the training, test and power seeds against the notebook formulas.
    seed = original.RANDOM_SEED
    primary = PRIMARY_EXPERIMENT.seed_scheme(1)
    structure = STRUCTURE_EXPERIMENT.seed_scheme(4)
    sensitivity = SENSITIVITY_EXPERIMENT.seed_scheme(5)

    assert primary.training_seed(263, 7) == seed + 1 * 100000 + 263 * 100 + 7
    assert primary.test_seed() == seed + 10000 + 1
    assert primary.power_seed(263, 7) == seed + 500000 + 1 * 100000 + 263 * 100 + 7
    assert structure.test_seed() == seed + 20000 + 4
    assert structure.power_seed(600, 1) == seed + 700000 + 4 * 100000 + 600 * 100 + 1
    assert sensitivity.test_seed() == seed + 30000
    assert sensitivity.power_seed(100, 2) == seed + 900000 + 5 * 100000 + 100 * 100 + 2


def test_repetition_matches_original_notebook_loop():
    # Regression test: one repetition equals the original primary-experiment loop body.
    effect_index = 1
    effect_size = "medium"
    sample_size = 150
    repetition = 3
    scheme = PRIMARY_EXPERIMENT.seed_scheme(effect_index)

    test_data, test_complete = original.simulate_dtr_data(
        400, 2, 4, effect_size, "medium", "linear", 0.0, scheme.test_seed()
    )
    truth = original.calculate_simulation_truth(test_complete, 2, 4, effect_size, "linear")
    training_data, _ = original.simulate_dtr_data(
        sample_size,
        2,
        4,
        effect_size,
        "medium",
        "linear",
        0.0,
        original.RANDOM_SEED + effect_index * 100000 + sample_size * 100 + repetition,
    )
    original_fit = original.fit_simulation_qlearning(training_data, 2, 4)
    original_summary, _ = original.evaluate_simulation_policy(
        original_fit, test_data, truth, 2, 4, effect_size, "linear"
    )

    population = dtr_qlearn.make_test_population(
        SimulationCondition(effect_size=effect_size), scheme, test_size=400
    )
    row = dtr_qlearn.run_simulation_repetition(
        SimulationCondition(effect_size=effect_size), sample_size, repetition, population, scheme
    )

    for key, value in original_summary.iloc[0].items():
        assert row[key] == pytest.approx(value), key


def test_default_seed_scheme_is_thesis_primary_small_signal():
    # Documents the default seed scheme.
    scheme = SeedScheme()

    assert scheme.test_seed() == PRIMARY_EXPERIMENT.seed_scheme(0).test_seed()

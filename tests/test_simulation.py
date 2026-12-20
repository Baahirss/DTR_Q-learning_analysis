"""Tests for the synthetic data generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from reference import original_thesis_code as original

import dtr_qlearn
from dtr_qlearn import simulate_dtr_data, simulation_expected_rewards


def test_simulated_data_has_one_row_per_participant_and_stage():
    # Checks the long format of the simulated data.
    model_data, complete_data = simulate_dtr_data(50, stages=3, action_count=4, random_seed=1)

    assert len(model_data) == 150
    assert len(complete_data) == 150
    assert not model_data.duplicated(["patient_id", "stage"]).any()
    assert set(model_data["stage"]) == {1, 2, 3}


def test_same_seed_gives_identical_data():
    # Checks that a fixed seed makes the generator reproducible.
    first, _ = simulate_dtr_data(80, random_seed=123)
    second, _ = simulate_dtr_data(80, random_seed=123)

    assert first.equals(second)


def test_different_seeds_give_different_data():
    # Checks that the seed changes the generated data.
    first, _ = simulate_dtr_data(80, random_seed=1)
    second, _ = simulate_dtr_data(80, random_seed=2)

    assert not first["reward"].equals(second["reward"])


def test_treatments_are_never_repeated_within_a_participant():
    # Checks that treatment sequences are drawn without replacement.
    model_data, _ = simulate_dtr_data(200, stages=4, action_count=4, random_seed=5)
    treatments_per_participant = model_data.groupby("patient_id")["action"].nunique()

    assert treatments_per_participant.eq(4).all()


def test_history_columns_describe_earlier_treatments():
    # Checks the previous-treatment and received-treatment columns.
    model_data, _ = simulate_dtr_data(30, random_seed=9)
    stage_1 = model_data[model_data["stage"].eq(1)].set_index("patient_id")
    stage_2 = model_data[model_data["stage"].eq(2)].set_index("patient_id")

    assert stage_1["previous_action"].eq("none").all()
    assert stage_1["previous_reward"].eq(0).all()
    assert stage_2["previous_action"].equals(stage_1["action"])
    assert np.allclose(stage_2["previous_reward"], stage_1["reward"])

    for patient_id, row in stage_2.iterrows():
        assert row[f"received_{stage_1.loc[patient_id, 'action']}"] == 1


def test_missingness_only_affects_model_data():
    # Checks that missing values are added to model data and not to complete data.
    model_data, complete_data = simulate_dtr_data(400, missingness=0.2, random_seed=4)
    missing_share = model_data["x1"].isna().mean()

    assert 0.1 < missing_share < 0.3
    assert complete_data["x1"].notna().all()
    assert model_data["true_x1"].notna().all()


def test_no_missingness_by_default():
    # Checks that the default dataset is complete.
    model_data, _ = simulate_dtr_data(100, random_seed=4)

    assert model_data[["x1", "x2", "x3", "x4", "x5"]].notna().all().all()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"sample_size": 0}, "at least 1"),
        ({"sample_size": 10, "stages": 5}, "stages"),
        ({"sample_size": 10, "stages": 1}, "stages"),
        ({"sample_size": 10, "action_count": 5}, "treatments"),
        ({"sample_size": 10, "stages": 3, "action_count": 2}, "cannot exceed"),
        ({"sample_size": 10, "effect_size": "huge"}, "Unknown effect size"),
        ({"sample_size": 10, "effect_size": -1.0}, "positive"),
        ({"sample_size": 10, "noise_level": "extreme"}, "Unknown noise level"),
        ({"sample_size": 10, "scenario": "quadratic"}, "Unknown simulation scenario"),
        ({"sample_size": 10, "missingness": 1.0}, "below 1"),
        ({"sample_size": 10, "missingness": float("nan")}, "finite"),
    ],
)
def test_invalid_simulation_settings_raise_clear_errors(arguments, message):
    # Checks that unsupported settings are rejected with a helpful message.
    with pytest.raises(ValueError, match=message):
        simulate_dtr_data(**arguments)


def test_non_integer_sample_size_is_rejected():
    # Checks that a decimal sample size is not silently rounded.
    with pytest.raises(TypeError):
        simulate_dtr_data(10.5)


def test_numeric_effect_size_equals_matching_label():
    # Checks that a numeric multiplier gives the same data as its thesis label.
    labelled, _ = simulate_dtr_data(60, effect_size="large", random_seed=3)
    numeric, _ = simulate_dtr_data(60, effect_size=1.5, random_seed=3)

    assert labelled.equals(numeric)


def test_previous_response_changes_the_optimal_next_treatment():
    # Repeats the thesis check that the simulation is response-adaptive.
    response_check = pd.DataFrame(
        {variable: [0.0, 0.0] for variable in ["x1", "x2", "x3", "x4", "x5"]}
    )
    values = simulation_expected_rewards(
        response_check,
        stage=2,
        action_names=dtr_qlearn.get_simulation_actions(4),
        previous_reward=np.array([-4.0, 4.0]),
        effect_size="medium",
        scenario="linear",
    )

    assert values.argmax(axis=1)[0] != values.argmax(axis=1)[1]


@pytest.mark.parametrize(
    ("stages", "action_count", "effect_size", "noise_level", "scenario", "missingness"),
    [
        (2, 4, "medium", "medium", "linear", 0.0),
        (2, 3, "small", "low", "linear", 0.1),
        (3, 4, "large", "high", "nonlinear", 0.2),
        (4, 4, "medium", "medium", "nonlinear", 0.0),
        (2, 2, "small", "medium", "linear", 0.0),
    ],
)
def test_generator_matches_original_thesis_code(
    stages, action_count, effect_size, noise_level, scenario, missingness
):
    # Regression test: the package generator must equal the original notebook generator.
    original_model, original_complete = original.simulate_dtr_data(
        70, stages, action_count, effect_size, noise_level, scenario, missingness, 2026
    )
    package_model, package_complete = simulate_dtr_data(
        70, stages, action_count, effect_size, noise_level, scenario, missingness, 2026
    )

    assert package_model.equals(original_model)
    assert package_complete.equals(original_complete)

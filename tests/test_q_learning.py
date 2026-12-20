"""Tests for the Q-learning model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import ECOACH_ACTIONS
from reference import original_thesis_code as original

from dtr_qlearn import (
    DTRDataError,
    InsufficientDataError,
    InvalidTreatmentError,
    QLearning,
    add_treatment_history,
    simulate_dtr_data,
    simulation_q_learning,
)


def test_fit_creates_one_model_per_stage_and_treatment(fitted_simulation_model):
    # Checks that backward induction fitted every stage-treatment model.
    stage_models = fitted_simulation_model.stage_models

    assert sorted(stage_models) == [1, 2]

    for models in stage_models.values():
        assert sorted(models) == fitted_simulation_model.actions


def test_predict_stage_adds_values_and_recommendations(small_simulation, fitted_simulation_model):
    # Checks the columns and logic of one-stage predictions.
    model_data, _ = small_simulation
    stage_2 = model_data[model_data["stage"].eq(2)]
    predictions = fitted_simulation_model.predict_stage(stage_2, stage=2)

    for action in fitted_simulation_model.actions:
        assert f"q_{action}" in predictions.columns
        assert f"eligible_q_{action}" in predictions.columns

    assert predictions["q_margin"].ge(0).all()
    assert predictions["recommended_action"].ne(predictions["previous_action"]).all()
    assert np.isfinite(predictions["recommended_value"]).all()


def test_received_treatments_are_not_recommended_again():
    # Checks the no-repeat rule across several stages.
    model_data, _ = simulate_dtr_data(300, stages=3, action_count=4, random_seed=8)
    model = simulation_q_learning(4).fit(model_data)
    stage_3 = model_data[model_data["stage"].eq(3)]
    predictions = model.predict_stage(stage_3, stage=3)

    for action in model.actions:
        received_rows = predictions[f"received_{action}"].eq(1)
        assert predictions.loc[received_rows, f"eligible_q_{action}"].isna().all()
        assert predictions.loc[received_rows, "recommended_action"].ne(action).all()


def test_predict_returns_one_recommendation_per_row(small_simulation, fitted_simulation_model):
    # Checks that predict keeps the original row order.
    model_data, _ = small_simulation
    predictions = fitted_simulation_model.predict(model_data)

    assert predictions.index.equals(model_data.index)
    assert predictions["recommended_action"].notna().all()


def test_fitting_is_reproducible(small_simulation):
    # Checks that refitting the same data gives the same recommendations.
    model_data, _ = small_simulation
    first = simulation_q_learning(4).fit(model_data).predict(model_data)
    second = simulation_q_learning(4).fit(model_data).predict(model_data)

    assert first["recommended_action"].equals(second["recommended_action"])
    assert np.allclose(first["recommended_value"], second["recommended_value"])


def test_small_treatment_groups_are_reported_as_invalid_fit():
    # Checks the thesis rule that every stage-treatment group needs five participants.
    model_data, _ = simulate_dtr_data(12, random_seed=1)
    model = simulation_q_learning(4)
    result = model.fit_or_report(model_data)

    assert not result.computationally_valid_fit
    assert result.minimum_action_count < 5

    with pytest.raises(InsufficientDataError):
        model.fit(model_data)


def test_predict_before_fit_raises_error(small_simulation):
    # Checks that an unfitted model explains what to do.
    model_data, _ = small_simulation

    with pytest.raises(RuntimeError, match="fit"):
        simulation_q_learning(4).predict(model_data)


def test_unknown_treatment_is_rejected(small_simulation):
    # Checks that treatments outside the declared list are not ignored.
    model_data, _ = small_simulation
    model_data = model_data.copy()
    model_data.loc[0, "action"] = "treatment_9"

    with pytest.raises(InvalidTreatmentError, match="treatment_9"):
        simulation_q_learning(4).fit(model_data)


def test_missing_treatment_is_rejected(small_simulation):
    # Checks that a missing treatment label is reported.
    model_data, _ = small_simulation
    model_data = model_data.copy()
    model_data["action"] = model_data["action"].astype(object)
    model_data.loc[0, "action"] = None

    with pytest.raises(InvalidTreatmentError):
        simulation_q_learning(4).fit(model_data)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_rewards_are_rejected(small_simulation, bad_value):
    # Checks that missing or infinite rewards stop the fit.
    model_data, _ = small_simulation
    model_data = model_data.copy()
    model_data.loc[3, "reward"] = bad_value

    with pytest.raises(DTRDataError, match="finite"):
        simulation_q_learning(4).fit(model_data)


def test_missing_columns_are_reported(small_simulation):
    # Checks that missing state variables are named in the error.
    model_data, _ = small_simulation

    with pytest.raises(DTRDataError, match="x3"):
        simulation_q_learning(4).fit(model_data.drop(columns="x3"))


def test_duplicate_participant_stage_rows_are_rejected(small_simulation):
    # Checks that each participant has one row per stage.
    model_data, _ = small_simulation
    duplicated = pd.concat([model_data, model_data.iloc[[0]]], ignore_index=True)

    with pytest.raises(DTRDataError, match="one row per stage"):
        simulation_q_learning(4).fit(duplicated)


def test_empty_data_are_rejected(small_simulation):
    # Checks the error for an empty training table.
    model_data, _ = small_simulation

    with pytest.raises(DTRDataError, match="empty"):
        simulation_q_learning(4).fit(model_data.iloc[0:0])


def test_wrong_input_type_is_rejected():
    # Checks the error for a non-DataFrame input.
    with pytest.raises(TypeError, match="DataFrame"):
        simulation_q_learning(4).fit([[1, 2, 3]])


def test_missing_state_values_are_imputed():
    # Checks that missing baseline values do not stop fitting or prediction.
    model_data, _ = simulate_dtr_data(150, missingness=0.2, random_seed=2)
    predictions = simulation_q_learning(4).fit(model_data).predict(model_data)

    assert predictions["recommended_action"].notna().all()


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"actions": ["only_one"]}, ValueError),
        ({"actions": ["a", "a"]}, ValueError),
        ({"ridge_alpha": -1.0}, ValueError),
        ({"minimum_action_size": 0}, ValueError),
    ],
)
def test_invalid_model_settings_are_rejected(arguments, error):
    # Checks the constructor validation.
    settings = {"actions": ["a", "b"], "numeric_variables": ["x1"]}
    settings.update(arguments)

    with pytest.raises(error):
        QLearning(**settings)


def test_single_string_variables_are_rejected(small_simulation):
    # Checks that a variable name string is not split into characters.
    model_data, _ = small_simulation
    model = QLearning(["treatment_1", "treatment_2", "treatment_3", "treatment_4"], "x1")

    with pytest.raises(TypeError, match="list"):
        model.fit(model_data)


def test_add_treatment_history_creates_simulation_history_columns():
    # Checks that the helper reproduces the history columns of the simulator.
    model_data, _ = simulate_dtr_data(40, stages=3, action_count=4, random_seed=6)
    minimal = model_data[["patient_id", "stage", "action", "reward"]]
    history = add_treatment_history(
        minimal, ["treatment_1", "treatment_2", "treatment_3", "treatment_4"]
    )
    expected = model_data.sort_values(["patient_id", "stage"]).reset_index(drop=True)

    assert history["previous_action"].tolist() == expected["previous_action"].tolist()
    assert np.allclose(history["previous_reward"], expected["previous_reward"])

    for action in ["treatment_1", "treatment_2", "treatment_3", "treatment_4"]:
        assert history[f"received_{action}"].tolist() == expected[f"received_{action}"].tolist()


def test_simulation_model_matches_original_thesis_code():
    # Regression test: recommendations and values equal the original simulation Q-learning.
    model_data, _ = simulate_dtr_data(250, stages=3, action_count=4, random_seed=2026)
    original_fit = original.fit_simulation_qlearning(model_data, stages=3, action_count=4)
    model = simulation_q_learning(4).fit(model_data)

    for stage in [1, 2, 3]:
        stage_data = model_data[model_data["stage"].eq(stage)]
        original_predictions = original.predict_simulation_stage(
            stage_data, original_fit["stage_models"][stage], model.actions
        )
        package_predictions = model.predict_stage(stage_data, stage)

        assert original_predictions["recommended_action"].equals(
            package_predictions["recommended_action"]
        )
        assert np.allclose(
            original_predictions["recommended_value"], package_predictions["recommended_value"]
        )


def ecoach_model() -> QLearning:
    # Configures the generic model exactly like the thesis real-data Q-learning.
    def weight_management_rule(data, stage, action):
        # Excludes weight management when BMI is below 17.5, as in the thesis.
        if action != "weight_management":
            return np.ones(len(data), dtype=bool)

        return ~data["bmi_before"].lt(17.5).to_numpy()

    return QLearning(
        ECOACH_ACTIONS,
        numeric_variables={1: original.stage_1_numeric, 2: original.stage_2_numeric},
        categorical_variables={1: original.stage_1_categorical, 2: original.stage_2_categorical},
        prevent_repeated_actions=True,
        eligibility_rule=weight_management_rule,
    )


def ecoach_long_data(data: pd.DataFrame) -> pd.DataFrame:
    # Renames the physical-function reward columns to the package names.
    long_data = data.rename(
        columns={
            "reward_physical_function": "reward",
            "previous_reward_physical_function": "previous_reward",
        }
    )
    long_data["previous_action"] = long_data["previous_action"].astype(object)
    return long_data


def test_real_data_q_learning_matches_original_thesis_code(ecoach_shaped_data):
    # Regression test: the generic model reproduces the original two-stage real-data analysis.
    original_result = original.fit_qlearning(
        ecoach_shaped_data, ecoach_shaped_data, outcome="physical_function"
    )
    assert original_result["computationally_valid_fit"]
    original_policy = original_result["policy"].set_index("patient_id")

    long_data = ecoach_long_data(ecoach_shaped_data)
    model = ecoach_model().fit(long_data)

    for stage in [1, 2]:
        stage_data = long_data[long_data["stage"].eq(stage)]
        predictions = model.predict_stage(stage_data, stage).set_index("patient_id")
        predictions = predictions.loc[original_policy.index]

        assert predictions["recommended_action"].tolist() == (
            original_policy[f"recommended_stage_{stage}_action"].tolist()
        )
        assert np.allclose(
            predictions["recommended_value"], original_policy[f"recommended_stage_{stage}_value"]
        )
        assert np.allclose(predictions["q_margin"], original_policy[f"stage_{stage}_q_margin"])

        for action in ECOACH_ACTIONS:
            assert np.allclose(
                predictions[f"eligible_q_{action}"],
                original_policy[f"eligible_q{stage}_{action}"],
                equal_nan=True,
            )

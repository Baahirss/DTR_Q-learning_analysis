"""Shared test fixtures. All data are synthetic; no study data are used."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Makes the verbatim copy of the original thesis code importable as "reference".
sys.path.insert(0, str(Path(__file__).resolve().parent))

ECOACH_ACTIONS = ["no_intervention", "physical_activity", "sleep", "weight_management"]


@pytest.fixture
def small_simulation():
    # Returns a small simulated training dataset and its complete version.
    from dtr_qlearn import simulate_dtr_data

    return simulate_dtr_data(120, random_seed=7)


@pytest.fixture
def fitted_simulation_model(small_simulation):
    # Returns a Q-learning model fitted to the small simulated dataset.
    from dtr_qlearn import simulation_q_learning

    model_data, _ = small_simulation
    model = simulation_q_learning(4)
    model.fit(model_data)
    return model


def make_ecoach_shaped_data(participants: int, random_seed: int) -> pd.DataFrame:
    # Creates synthetic data with the column structure of the thesis real-data analysis.
    generator = np.random.default_rng(random_seed)
    rows = []

    for patient_number in range(1, participants + 1):
        sequence = generator.permutation(ECOACH_ACTIONS)[:2]
        baseline = {
            "age": generator.normal(65, 8),
            "sex": generator.choice(["female", "male"]),
            "oa_type": generator.choice(["hip", "knee", "both"]),
        }
        previous_reward = np.nan
        previous_action = np.nan

        for stage in [1, 2]:
            reward = generator.normal(2, 6)
            rows.append(
                {
                    "patient_id": f"synthetic_{patient_number}",
                    "stage": stage,
                    "action": sequence[stage - 1],
                    **baseline,
                    "bmi_before": generator.normal(28, 5),
                    "physical_function_before": generator.normal(60, 15),
                    "pain_before": generator.normal(5, 2),
                    "stiffness_before": generator.normal(5, 2),
                    "physical_activity_before": generator.normal(3, 1),
                    "participation_before": generator.normal(3, 1),
                    "reward_physical_function": reward,
                    "reward_pain": generator.normal(0.3, 1.5),
                    "reward_participation": generator.normal(0.1, 0.5),
                    "previous_action": previous_action,
                    "previous_reward_physical_function": previous_reward,
                    "previous_reward_pain": np.nan,
                    "previous_reward_participation": np.nan,
                }
            )
            previous_reward = reward
            previous_action = sequence[stage - 1]

    data = pd.DataFrame(rows)

    # A few low BMI values make the weight-management eligibility rule active.
    low_bmi_rows = data.index[:6]
    data.loc[low_bmi_rows, "bmi_before"] = 16.5
    return data


@pytest.fixture
def ecoach_shaped_data():
    # Returns synthetic two-stage data shaped like the thesis real-data analysis.
    return make_ecoach_shaped_data(160, random_seed=3)

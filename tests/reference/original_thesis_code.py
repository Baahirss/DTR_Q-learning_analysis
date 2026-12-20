"""Verbatim copy of the original thesis functions, used only by the regression tests.

Extracted automatically from research/DTR_SS_analysis.ipynb. The code below is
intentionally left unchanged, including its original style, so that the refactored
package can be compared with the implementation that produced the thesis results.
"""
# ruff: noqa
# mypy: ignore-errors
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 2026
MINIMUM_ACTION_SIZE = 5
RIDGE_ALPHA = 1.0
CROSS_FIT_FOLDS = 5

# ---- Notebook cell 18 ----

#Select the state variables.
stage_1_variables = [
    "age", "sex", "oa_type", "bmi_before", "physical_function_before",
    "pain_before", "stiffness_before", "physical_activity_before",
    "participation_before",
]


stage_2_variables = stage_1_variables + [
    "previous_action", "previous_reward",
]


stage_1_numeric = [
    "age", "bmi_before", "physical_function_before", "pain_before",
    "stiffness_before", "physical_activity_before", "participation_before",
]


stage_2_numeric = stage_1_numeric + ["previous_reward"]


stage_1_categorical = ["sex", "oa_type"]


stage_2_categorical = stage_1_categorical + ["previous_action"]


#Define the three rewards.
reward_settings = {
    "physical_function": {
        "reward_column": "reward_physical_function",
        "previous_reward_column": "previous_reward_physical_function",
        "formula": "physical_function_after - physical_function_before",
        "positive_direction": "Improved physical function",
        "unit": "HOOS/KOOS points",
    },
    "pain": {
        "reward_column": "reward_pain",
        "previous_reward_column": "previous_reward_pain",
        "formula": "pain_before - pain_after",
        "positive_direction": "Reduced pain",
        "unit": "NRS points",
    },
    "participation": {
        "reward_column": "reward_participation",
        "previous_reward_column": "previous_reward_participation",
        "formula": "participation_after - participation_before",
        "positive_direction": "Improved participation",
        "unit": "Mean of 8 PROMIS item scores",
    },
}


#Prepare one outcome for Q-learning.
def prepare_qlearning_data(data, outcome="physical_function"):
    if outcome not in reward_settings:
        raise ValueError(f"Unknown outcome: {outcome}")

    reward_column = reward_settings[outcome]["reward_column"]
    previous_reward_column = reward_settings[outcome]["previous_reward_column"]

    stage_1_data = data[data["stage"].eq(1)].copy()
    stage_2_data = data[data["stage"].eq(2)].copy()

    stage_1_data["reward"] = pd.to_numeric(stage_1_data[reward_column], errors="coerce")
    stage_2_data["reward"] = pd.to_numeric(stage_2_data[reward_column], errors="coerce")
    stage_2_data["previous_reward"] = pd.to_numeric(
        stage_2_data[previous_reward_column], errors="coerce"
    )

    required_columns = ["patient_id", "action", "reward"]
    stage_1_data = stage_1_data[required_columns + stage_1_variables].copy()
    stage_2_data = stage_2_data[required_columns + stage_2_variables].copy()

    stage_1_data[stage_1_numeric] = stage_1_data[stage_1_numeric].apply(
        pd.to_numeric, errors="coerce"
    )
    stage_2_data[stage_2_numeric] = stage_2_data[stage_2_numeric].apply(
        pd.to_numeric, errors="coerce"
    )

    if stage_1_data["reward"].isna().any() or stage_2_data["reward"].isna().any():
        raise ValueError(f"The {outcome} reward is missing in the modeling dataset.")

    return stage_1_data, stage_2_data


# ---- Notebook cell 20 ----

#Define the possible treatments.
actions = [
    "no_intervention", "physical_activity",
    "sleep", "weight_management",
]


#Create one Q-learning regression model.
def create_q_model(numeric_variables, categorical_variables):
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_transformer, numeric_variables),
        ("categorical", categorical_transformer, categorical_variables),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", Ridge(alpha=RIDGE_ALPHA)),
    ])


stage_1_model = create_q_model(stage_1_numeric, stage_1_categorical)


stage_2_model = create_q_model(stage_2_numeric, stage_2_categorical)


#Fit one model for one treatment.
def fit_action_model(data, variables, action_name, target_name, base_model):
    action_data = data[data["action"].eq(action_name)]

    if action_data.empty:
        raise ValueError(f"No rows are available for {action_name}.")

    model = clone(base_model)
    model.fit(action_data[variables], action_data[target_name])
    return model


#Add treatment eligibility, recommendations and Q-value margins.
def add_policy_recommendations(results, stage):
    q_columns = [f"q{stage}_{action}" for action in actions]
    eligible_columns = [f"eligible_q{stage}_{action}" for action in actions]

    for q_column, eligible_column in zip(q_columns, eligible_columns):
        results[eligible_column] = results[q_column]

    results.loc[
        results["bmi_before"].lt(17.5),
        f"eligible_q{stage}_weight_management",
    ] = np.nan

    if stage == 2:
        for action in actions:
            results.loc[
                results["previous_action"].eq(action),
                f"eligible_q2_{action}",
            ] = np.nan

    eligible_values = results[eligible_columns].fillna(-np.inf).to_numpy()

    if np.isneginf(eligible_values).all(axis=1).any():
        raise ValueError(f"At least one Stage {stage} row has no eligible treatment.")

    ranked_actions = np.argsort(eligible_values, axis=1)
    best_index = ranked_actions[:, -1]
    second_index = ranked_actions[:, -2]
    action_array = np.asarray(actions)
    row_index = np.arange(len(results))

    results[f"recommended_stage_{stage}_action"] = action_array[best_index]
    results[f"recommended_stage_{stage}_value"] = eligible_values[row_index, best_index]
    results[f"second_best_stage_{stage}_action"] = action_array[second_index]
    results[f"second_best_stage_{stage}_value"] = eligible_values[row_index, second_index]
    results[f"stage_{stage}_q_margin"] = (
        results[f"recommended_stage_{stage}_value"]
        - results[f"second_best_stage_{stage}_value"]
    )

    return results


#Predict all treatment Q-values at one stage.
def predict_stage(data, models, stage):
    variables = stage_1_variables if stage == 1 else stage_2_variables
    results = data.copy()

    for action, model in models.items():
        results[f"q{stage}_{action}"] = model.predict(results[variables])

    return add_policy_recommendations(results, stage)


#Fit Q-learning to one participant sample.
def fit_qlearning(
    training_data,
    prediction_data,
    outcome="physical_function",
    minimum_action_size=MINIMUM_ACTION_SIZE,
):
    training_stage_1, training_stage_2 = prepare_qlearning_data(
        training_data, outcome
    )
    prediction_stage_1, prediction_stage_2 = prepare_qlearning_data(
        prediction_data, outcome
    )

    stage_1_counts = training_stage_1["action"].value_counts().reindex(
        actions, fill_value=0
    )
    stage_2_counts = training_stage_2["action"].value_counts().reindex(
        actions, fill_value=0
    )
    minimum_count = int(min(stage_1_counts.min(), stage_2_counts.min()))

    if minimum_count < minimum_action_size:
        return {
            "outcome": outcome,
            "computationally_valid_fit": False,
            "failure_reason": (
                f"At least one stage-action group had fewer than "
                f"{minimum_action_size} participants."
            ),
            "minimum_action_count": minimum_count,
            "stage_1_counts": stage_1_counts,
            "stage_2_counts": stage_2_counts,
        }

    #Fit the final stage first.
    stage_2_models = {
        action: fit_action_model(
            training_stage_2, stage_2_variables,
            action, "reward", stage_2_model,
        )
        for action in actions
    }

    training_stage_2_results = predict_stage(
        training_stage_2, stage_2_models, stage=2
    )

    #Add the estimated future value to the Stage 1 reward.
    training_stage_1 = training_stage_1.merge(
        training_stage_2_results[
            ["patient_id", "recommended_stage_2_value"]
        ],
        on="patient_id", how="left", validate="one_to_one",
    )
    training_stage_1["pseudo_outcome"] = (
        training_stage_1["reward"]
        + training_stage_1["recommended_stage_2_value"]
    )

    #Fit the first stage.
    stage_1_models = {
        action: fit_action_model(
            training_stage_1, stage_1_variables,
            action, "pseudo_outcome", stage_1_model,
        )
        for action in actions
    }

    prediction_stage_1_results = predict_stage(
        prediction_stage_1, stage_1_models, stage=1
    )
    prediction_stage_2_results = predict_stage(
        prediction_stage_2, stage_2_models, stage=2
    )

    stage_1_columns = [
        "patient_id", "action",
        *[f"q1_{action}" for action in actions],
        *[f"eligible_q1_{action}" for action in actions],
        "recommended_stage_1_action", "recommended_stage_1_value",
        "second_best_stage_1_action", "second_best_stage_1_value",
        "stage_1_q_margin",
    ]

    stage_2_columns = [
        "patient_id", "action", "previous_action",
        *[f"q2_{action}" for action in actions],
        *[f"eligible_q2_{action}" for action in actions],
        "recommended_stage_2_action", "recommended_stage_2_value",
        "second_best_stage_2_action", "second_best_stage_2_value",
        "stage_2_q_margin",
    ]

    stage_1_policy = prediction_stage_1_results[stage_1_columns].rename(
        columns={"action": "observed_stage_1_action"}
    )
    stage_2_policy = prediction_stage_2_results[stage_2_columns].rename(
        columns={"action": "observed_stage_2_action"}
    )

    policy = stage_1_policy.merge(
        stage_2_policy,
        on="patient_id",
        how="inner",
        validate="one_to_one",
    )

    assert policy["recommended_stage_2_action"].ne(
        policy["previous_action"]
    ).all()
    assert policy["stage_1_q_margin"].ge(0).all()
    assert policy["stage_2_q_margin"].ge(0).all()

    return {
        "outcome": outcome,
        "computationally_valid_fit": True,
        "failure_reason": None,
        "minimum_action_count": minimum_count,
        "policy": policy,
        "stage_1_counts": stage_1_counts,
        "stage_2_counts": stage_2_counts,
        "stage_1_models": stage_1_models,
        "stage_2_models": stage_2_models,
    }


#Summarize the model-predicted policy value.
def summarize_policy_value(
    policy,
    evaluation_data,
    outcome="physical_function",
    estimator="full_sample_plugin",
):
    reward_column = reward_settings[outcome]["reward_column"]

    observed_values = (
        evaluation_data.groupby("patient_id")[reward_column]
        .sum()
        .rename("observed_cumulative_reward")
        .reset_index()
    )

    value_data = policy[
        ["patient_id", "recommended_stage_1_value"]
    ].merge(
        observed_values,
        on="patient_id",
        how="left",
        validate="one_to_one",
    )

    predicted_value = value_data["recommended_stage_1_value"].mean()
    observed_value = value_data["observed_cumulative_reward"].mean()

    return {
        "outcome": outcome,
        "estimator": estimator,
        "participants": len(value_data),
        "observed_average_cumulative_reward": observed_value,
        "model_predicted_policy_value": predicted_value,
        "model_predicted_value_difference": predicted_value - observed_value,
    }


#Create out-of-sample predictions with participant-level cross-fitting.
def cross_fit_qlearning(
    data,
    outcome="physical_function",
    folds=CROSS_FIT_FOLDS,
    random_seed=RANDOM_SEED,
):
    patient_ids = data["patient_id"].drop_duplicates().to_numpy()
    splitter = KFold(
        n_splits=folds,
        shuffle=True,
        random_state=random_seed,
    )

    policies = []
    fold_results = []

    for fold, (training_index, test_index) in enumerate(
        splitter.split(patient_ids), start=1
    ):
        training_ids = patient_ids[training_index]
        test_ids = patient_ids[test_index]

        training_data = data[data["patient_id"].isin(training_ids)]
        test_data = data[data["patient_id"].isin(test_ids)]
        result = fit_qlearning(training_data, test_data, outcome)
        valid_fit = result["computationally_valid_fit"]

        fold_results.append({
            "fold": fold,
            "training_participants": len(training_ids),
            "test_participants": len(test_ids),
            "minimum_action_count": result["minimum_action_count"],
            "computationally_valid_fit": valid_fit,
        })

        if valid_fit:
            fold_policy = result["policy"].copy()
            fold_policy["fold"] = fold
            policies.append(fold_policy)

    fold_results = pd.DataFrame(fold_results)

    if not fold_results["computationally_valid_fit"].all():
        return {
            "computationally_valid_fit": False,
            "fold_results": fold_results,
            "policy": None,
        }

    policy = pd.concat(policies, ignore_index=True)

    assert len(policy) == len(patient_ids)
    assert policy["patient_id"].nunique() == len(patient_ids)

    return {
        "computationally_valid_fit": True,
        "fold_results": fold_results,
        "policy": policy,
    }


#Create a participant-level bootstrap sample with unique copied IDs.
def make_participant_bootstrap_sample(data, sample_size, generator):
    patient_ids = data["patient_id"].drop_duplicates().to_numpy()
    sampled_ids = generator.choice(
        patient_ids, size=sample_size, replace=True
    )
    sampled_tables = []

    for bootstrap_id, patient_id in enumerate(sampled_ids, start=1):
        patient_rows = data[data["patient_id"].eq(patient_id)].copy()
        patient_rows["patient_id"] = f"bootstrap_{bootstrap_id}"
        sampled_tables.append(patient_rows)

    return pd.concat(sampled_tables, ignore_index=True)


# ---- Notebook cell 28 ----

#Select the most common recommendation across repetitions.
def stable_mode(values):
    counts = values.value_counts()
    return sorted(counts[counts.eq(counts.max())].index)[0]


#Calculate agreement between every pair of repeated policies.
def calculate_pairwise_agreement(data, column, result_name):
    rows = []

    for sample_size, sample_data in data.groupby("sample_size"):
        repetitions = sample_data["repetition"].nunique()

        if repetitions == 1:
            agreement = 1.0
        else:
            counts = sample_data.groupby(["patient_id", column]).size()
            matching_pairs = counts.mul(counts - 1).groupby(level=0).sum()
            agreement = (matching_pairs / (repetitions * (repetitions - 1))).mean()

        rows.append({"sample_size": sample_size, result_name: agreement})

    return pd.DataFrame(rows)


# ---- Notebook cell 44 ----

#Set the simulation conditions.
SIMULATION_SAMPLE_SIZES = [50, 100, 150, 200, 263, 400, 600]


SIMULATION_EFFECT_SIZES = {"small": 0.5, "medium": 1.0, "large": 1.5}


SIMULATION_NOISE_LEVELS = {"low": 1.5, "medium": 2.5, "high": 4.0}


SIMULATION_MISSINGNESS_LEVELS = [0.0, 0.1, 0.2]


SIMULATION_SCENARIOS = ["linear", "nonlinear"]


SIMULATION_ACTIONS = ["treatment_1", "treatment_2", "treatment_3", "treatment_4"]


SIMULATION_STATE_VARIABLES = ["x1", "x2", "x3", "x4", "x5"]


#Return the available treatments.
def get_simulation_actions(action_count):
    if action_count < 2 or action_count > 4:
        raise ValueError("The number of treatments must be between 2 and 4.")

    return SIMULATION_ACTIONS[:action_count]


#Return complete values before simulated missingness.
def get_simulation_values(data, variable):
    true_column = f"true_{variable}"

    if true_column in data.columns:
        return data[true_column].to_numpy()

    return data[variable].to_numpy()


#Calculate the expected reward for every available treatment.
def simulation_expected_rewards(data, stage, action_names, previous_reward, effect_size, scenario):
    x1, x2, x3, x4, x5 = [
        get_simulation_values(data, variable)
        for variable in SIMULATION_STATE_VARIABLES
    ]

    previous_reward = np.asarray(previous_reward, dtype=float)

    if previous_reward.ndim == 0:
        previous_reward = np.repeat(previous_reward, len(data))

    response = np.tanh(previous_reward / 2)
    common_reward = 0.25 * x1 - 0.15 * x2 + 0.10 * x3 + 0.05 * (stage - 1)

    treatment_scores = np.column_stack([
        0.30 + 0.80 * x1 - 0.40 * x2 + 0.20 * x3 + 0.45 * response,
        0.20 - 0.50 * x1 + 0.70 * x2 - 0.20 * x3 + 0.30 * x4 - 0.55 * response,
        0.10 + 0.10 * x1 - 0.30 * x2 + 0.80 * x3 - 0.50 * x4 + 0.20 * x5 - 0.35 * response,
        -0.20 * x1 + 0.10 * x2 - 0.40 * x3 + 0.70 * x4 + 0.60 * x5 - 0.20 * response,
    ])

    stage_adjustments = np.array([0.08, -0.05, 0.06, -0.04]) * (stage - 1)

    if scenario == "nonlinear":
        nonlinear_scores = np.column_stack([
            0.50 * np.sin(x1) + 0.20 * x2 ** 2,
            0.40 * np.cos(x2) + 0.25 * x3 * x4,
            0.50 * np.tanh(x3 - x1) + 0.30 * (x5 > 0),
            0.40 * np.sin(x4 * x5) + 0.20 * x1 * x2,
        ])
        treatment_scores += nonlinear_scores

    elif scenario != "linear":
        raise ValueError(f"Unknown simulation scenario: {scenario}")

    action_count = len(action_names)

    return common_reward[:, None] + SIMULATION_EFFECT_SIZES[effect_size] * (
        treatment_scores[:, :action_count] + stage_adjustments[:action_count]
    )


#Generate one simulated DTR dataset.
def simulate_dtr_data(
    sample_size,
    stages=2,
    action_count=4,
    effect_size="medium",
    noise_level="medium",
    scenario="linear",
    missingness=0.0,
    random_seed=RANDOM_SEED,
):
    if stages < 2 or stages > 4:
        raise ValueError("The number of stages must be between 2 and 4.")

    if stages > action_count:
        raise ValueError("The number of stages cannot exceed the number of treatments.")

    if effect_size not in SIMULATION_EFFECT_SIZES:
        raise ValueError(f"Unknown effect size: {effect_size}")

    if noise_level not in SIMULATION_NOISE_LEVELS:
        raise ValueError(f"Unknown noise level: {noise_level}")

    if missingness < 0 or missingness >= 1:
        raise ValueError("Missingness must be between 0 and 1.")

    generator = np.random.default_rng(random_seed)
    action_names = get_simulation_actions(action_count)
    patient_ids = np.arange(1, sample_size + 1)

    complete_baseline = pd.DataFrame({
        f"true_{variable}": generator.normal(size=sample_size)
        for variable in SIMULATION_STATE_VARIABLES
    })

    for variable in SIMULATION_STATE_VARIABLES:
        complete_baseline[variable] = complete_baseline[f"true_{variable}"]

    complete_baseline.insert(0, "patient_id", patient_ids)
    model_baseline = complete_baseline.copy()

    for variable in SIMULATION_STATE_VARIABLES:
        missing_rows = generator.random(sample_size) < missingness
        model_baseline.loc[missing_rows, variable] = np.nan

    assigned_sequences = np.array([
        generator.permutation(action_names)[:stages]
        for _ in range(sample_size)
    ])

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

        action_index_map = {
            action: index
            for index, action in enumerate(action_names)
        }

        assigned_actions = assigned_sequences[:, stage - 1]
        assigned_indices = pd.Series(assigned_actions).map(action_index_map).to_numpy()
        expected_reward = expected_rewards[np.arange(sample_size), assigned_indices]

        observed_reward = expected_reward + generator.normal(
            scale=SIMULATION_NOISE_LEVELS[noise_level],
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


#Return the variables used by the simulated Q-models.
def get_simulation_model_variables(action_names):
    numeric_variables = (
        SIMULATION_STATE_VARIABLES
        + ["previous_reward"]
        + [f"received_{action}" for action in action_names]
    )
    categorical_variables = ["previous_action"]
    model_variables = numeric_variables + categorical_variables

    return numeric_variables, categorical_variables, model_variables


#Predict one simulated treatment stage.
def predict_simulation_stage(data, models, action_names):
    _, _, model_variables = get_simulation_model_variables(action_names)
    results = data.copy()

    for action, model in models.items():
        results[f"q_{action}"] = model.predict(results[model_variables])
        results[f"eligible_q_{action}"] = results[f"q_{action}"].mask(
            results[f"received_{action}"].eq(1),
            -np.inf,
        )

    eligible_columns = [f"eligible_q_{action}" for action in action_names]
    eligible_values = results[eligible_columns].to_numpy()

    if np.isneginf(eligible_values).all(axis=1).any():
        raise ValueError("At least one simulated row has no eligible treatment.")

    best_index = eligible_values.argmax(axis=1)
    row_index = np.arange(len(results))

    results["recommended_action"] = np.asarray(action_names)[best_index]
    results["recommended_value"] = eligible_values[row_index, best_index]

    return results


#Fit generic backward Q-learning to simulated data.
def fit_simulation_qlearning(data, stages, action_count, minimum_action_size=MINIMUM_ACTION_SIZE):
    action_names = get_simulation_actions(action_count)
    numeric_variables, categorical_variables, model_variables = (
        get_simulation_model_variables(action_names)
    )
    model_template = create_q_model(numeric_variables, categorical_variables)
    stage_models = {}
    future_values = None
    minimum_count = np.inf

    for stage in range(stages, 0, -1):
        stage_data = data[data["stage"].eq(stage)].copy()
        action_counts = stage_data["action"].value_counts().reindex(action_names, fill_value=0)
        minimum_count = min(minimum_count, action_counts.min())

        if action_counts.min() < minimum_action_size:
            return {
                "computationally_valid_fit": False,
                "failure_reason": f"At least one stage-treatment group had fewer than {minimum_action_size} participants.",
                "minimum_action_count": int(minimum_count),
                "stage_models": None,
                "state_variables": model_variables,
            }

        if future_values is None:
            stage_data["pseudo_outcome"] = stage_data["reward"]

        else:
            stage_data = stage_data.merge(
                future_values,
                on="patient_id",
                how="left",
                validate="one_to_one",
            )
            stage_data["pseudo_outcome"] = (
                stage_data["reward"] + stage_data["future_value"]
            )

        models = {
            action: fit_action_model(
                stage_data,
                model_variables,
                action,
                "pseudo_outcome",
                model_template,
            )
            for action in action_names
        }

        stage_models[stage] = models
        stage_predictions = predict_simulation_stage(
            stage_data,
            models,
            action_names,
        )

        future_values = stage_predictions[
            ["patient_id", "recommended_value"]
        ].rename(columns={"recommended_value": "future_value"})

    return {
        "computationally_valid_fit": True,
        "failure_reason": None,
        "minimum_action_count": int(minimum_count),
        "stage_models": stage_models,
        "state_variables": model_variables,
    }


#Calculate the known optimal response-adaptive sequence.
def calculate_simulation_truth(complete_data, stages, action_count, effect_size, scenario):
    action_names = get_simulation_actions(action_count)
    possible_sequences = list(permutations(action_names, stages))

    baseline = complete_data[
        complete_data["stage"].eq(1)
    ].sort_values("patient_id").reset_index(drop=True)

    sequence_values = np.zeros((len(possible_sequences), len(baseline)))

    for sequence_index, sequence in enumerate(possible_sequences):
        previous_reward = np.zeros(len(baseline))
        total_value = np.zeros(len(baseline))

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
    optimal_sequences = np.asarray(
        possible_sequences,
        dtype=object,
    )[best_sequence_index]

    truth = pd.DataFrame({
        "patient_id": baseline["patient_id"],
        "optimal_value": sequence_values.max(axis=0),
        "random_policy_value": sequence_values.mean(axis=0),
    })

    for stage in range(1, stages + 1):
        truth[f"optimal_action_stage_{stage}"] = optimal_sequences[:, stage - 1]

    return truth


#Evaluate a learned policy against the known truth.
def evaluate_simulation_policy(
    fit_result,
    model_test_data,
    truth,
    stages,
    action_count,
    effect_size,
    scenario,
):
    if not fit_result["computationally_valid_fit"]:
        raise ValueError("The simulated Q-learning fit was not computationally valid.")

    action_names = get_simulation_actions(action_count)
    action_index_map = {
        action: index
        for index, action in enumerate(action_names)
    }

    history = model_test_data[
        model_test_data["stage"].eq(1)
    ].sort_values("patient_id").reset_index(drop=True).copy()

    history["previous_reward"] = 0.0
    history["previous_action"] = "none"

    for action in action_names:
        history[f"received_{action}"] = 0

    learned_actions = {}
    learned_value = np.zeros(len(history))

    for stage in range(1, stages + 1):
        predictions = predict_simulation_stage(
            history,
            fit_result["stage_models"][stage],
            action_names,
        )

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

        selected_reward = expected_rewards[
            np.arange(len(history)),
            selected_indices,
        ]

        learned_actions[stage] = selected_actions
        learned_value += selected_reward
        history["previous_reward"] = selected_reward
        history["previous_action"] = selected_actions

        for action_index, action in enumerate(action_names):
            history.loc[
                selected_indices == action_index,
                f"received_{action}",
            ] = 1

    evaluation = truth.copy()
    evaluation["learned_value"] = learned_value

    for stage in range(1, stages + 1):
        evaluation[f"learned_action_stage_{stage}"] = learned_actions[stage]
        evaluation[f"stage_{stage}_correct"] = evaluation[
            f"learned_action_stage_{stage}"
        ].eq(evaluation[f"optimal_action_stage_{stage}"])

    correctness_columns = [
        f"stage_{stage}_correct"
        for stage in range(1, stages + 1)
    ]

    evaluation["exact_sequence_correct"] = evaluation[
        correctness_columns
    ].all(axis=1)

    optimal_value = evaluation["optimal_value"].mean()
    random_value = evaluation["random_policy_value"].mean()
    learned_policy_value = evaluation["learned_value"].mean()
    value_denominator = optimal_value - random_value

    normalized_value_recovery = (
        (learned_policy_value - random_value)
        / value_denominator
        * 100
        if abs(value_denominator) > 0.000001
        else np.nan
    )

    raw_value_recovery = (
        learned_policy_value / optimal_value * 100
        if abs(optimal_value) > 0.000001
        else np.nan
    )

    summary = {
        "test_participants": len(evaluation),
        "optimal_policy_value": optimal_value,
        "random_policy_value": random_value,
        "learned_policy_value": learned_policy_value,
        "regret": optimal_value - learned_policy_value,
        "raw_value_recovery_percentage": raw_value_recovery,
        "normalized_value_recovery_percentage": normalized_value_recovery,
        "exact_sequence_accuracy": evaluation["exact_sequence_correct"].mean() * 100,
    }

    for stage in range(1, stages + 1):
        summary[f"stage_{stage}_accuracy"] = evaluation[
            f"stage_{stage}_correct"
        ].mean() * 100

    return pd.DataFrame([summary]), evaluation


# ---- Notebook cell 52 ----

#Calculate a Wilson confidence interval for empirical power.
def wilson_power_interval(successes, attempts, z_value=1.96):
    proportion = successes / attempts
    denominator = 1 + z_value ** 2 / attempts
    centre = (proportion + z_value ** 2 / (2 * attempts)) / denominator
    half_width = (
        z_value
        * np.sqrt(
            proportion * (1 - proportion) / attempts
            + z_value ** 2 / (4 * attempts ** 2)
        )
        / denominator
    )

    return max(0, centre - half_width) * 100, min(1, centre + half_width) * 100

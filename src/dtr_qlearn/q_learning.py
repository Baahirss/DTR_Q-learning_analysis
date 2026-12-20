"""Backward-induction Q-learning for multi-stage dynamic treatment regimes.

The implementation follows the thesis analysis. A separate regularised linear
regression (Ridge) is fitted for every treatment at every stage. The final stage
is fitted first on the observed reward. Each earlier stage is then fitted on a
pseudo-outcome: the observed reward plus the highest predicted value among the
treatments that are eligible at the next stage.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dtr_qlearn.settings import MINIMUM_ACTION_SIZE, RIDGE_ALPHA
from dtr_qlearn.validation import (
    DTRDataError,
    InsufficientDataError,
    check_actions,
    check_finite_column,
    check_positive_integer,
    check_required_columns,
    check_stage_structure,
)

# A rule returns True for every row in which a treatment may be recommended.
EligibilityRule = Callable[[pd.DataFrame, int, str], "np.ndarray | pd.Series"]

# Variables may be the same at every stage or given separately for each stage.
StageVariables = Sequence[str] | Mapping[int, Sequence[str]]


def create_q_model(
    numeric_variables: Sequence[str],
    categorical_variables: Sequence[str],
    ridge_alpha: float = RIDGE_ALPHA,
) -> Pipeline:
    # Creates one Q-function regression model with the thesis preprocessing.
    """Create the preprocessing and Ridge regression pipeline used in the thesis.

    Numeric variables are imputed with the median and standardised. Categorical
    variables are imputed with the most frequent value and one-hot encoded.

    Parameters
    ----------
    numeric_variables:
        Names of the numeric state variables.
    categorical_variables:
        Names of the categorical state variables.
    ridge_alpha:
        Ridge regularisation strength. The thesis used 1.0.

    Returns
    -------
    sklearn.pipeline.Pipeline
        An unfitted pipeline.
    """
    numeric_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_transformer, list(numeric_variables)),
            ("categorical", categorical_transformer, list(categorical_variables)),
        ]
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=ridge_alpha)),
        ]
    )


def fit_action_model(
    data: pd.DataFrame,
    variables: Sequence[str],
    action_name: str,
    target_name: str,
    base_model: Pipeline,
) -> Pipeline:
    # Fits one copy of the base model to the rows that received one treatment.
    action_data = data[data["action"].eq(action_name)]

    if action_data.empty:
        raise InsufficientDataError(f"No rows are available for {action_name}.")

    model = clone(base_model)
    model.fit(action_data[list(variables)], action_data[target_name])
    return model


def add_treatment_history(data: pd.DataFrame, actions: Sequence[str]) -> pd.DataFrame:
    # Adds the previous treatment, previous reward and received-treatment indicators.
    """Add the history columns that the multi-stage Q-learning model expects.

    The input must contain one row per participant and stage with the columns
    ``patient_id``, ``stage``, ``action`` and ``reward``. The function adds
    ``previous_action`` ("none" at Stage 1), ``previous_reward`` (0 at Stage 1)
    and one ``received_<action>`` indicator per treatment, which is 1 when the
    participant received that treatment at an earlier stage.

    The simulated data from :func:`dtr_qlearn.simulate_dtr_data` already contain
    these columns, so this function is only needed for other datasets.
    """
    check_required_columns(data, ["patient_id", "stage", "action", "reward"])
    check_actions(data, actions)

    history = data.sort_values(["patient_id", "stage"]).copy()
    grouped = history.groupby("patient_id", sort=False)

    history["previous_action"] = grouped["action"].shift(1).fillna("none")
    history["previous_reward"] = grouped["reward"].shift(1).fillna(0.0)

    for action in actions:
        received_now = history["action"].eq(action).astype(int)
        received_before = received_now.groupby(history["patient_id"]).cumsum() - received_now
        history[f"received_{action}"] = received_before.clip(upper=1)

    return history.reset_index(drop=True)


@dataclass
class QLearningFit:
    """Result of fitting Q-learning to one dataset.

    Attributes
    ----------
    computationally_valid_fit:
        False when at least one stage-treatment group had fewer than the
        minimum number of participants. No models are stored in that case.
    failure_reason:
        Explanation of an invalid fit, otherwise None.
    minimum_action_count:
        Smallest stage-treatment group size found before fitting stopped.
    stage_models:
        Fitted models, indexed first by stage and then by treatment.
    """

    computationally_valid_fit: bool
    failure_reason: str | None
    minimum_action_count: int
    stage_models: dict[int, dict[str, Pipeline]] = field(default_factory=dict)


class QLearning:
    """Backward-induction Q-learning with one Ridge model per stage and treatment.

    Parameters
    ----------
    actions:
        Names of the possible treatments.
    numeric_variables:
        Numeric state variables. Give one list to use the same variables at
        every stage, or a dictionary that maps each stage number to its list.
    categorical_variables:
        Categorical state variables, given in the same way.
    stages:
        Number of treatment stages. Inferred from the data when omitted.
    ridge_alpha:
        Ridge regularisation strength. The thesis used 1.0.
    minimum_action_size:
        Smallest number of participants needed in every stage-treatment group.
        The thesis used 5.
    prevent_repeated_actions:
        When True, a treatment cannot be recommended again after it was
        received. This uses the ``received_<action>`` columns when present and
        otherwise the ``previous_action`` column.
    eligibility_rule:
        Optional extra rule. It receives the stage data, the stage number and a
        treatment name, and returns True for rows in which the treatment may be
        recommended.

    Examples
    --------
    >>> from dtr_qlearn import QLearning, simulate_dtr_data, simulation_model_variables
    >>> data, _ = simulate_dtr_data(200, random_seed=1)
    >>> numeric, categorical = simulation_model_variables(4)
    >>> model = QLearning(["treatment_1", "treatment_2", "treatment_3", "treatment_4"],
    ...                   numeric, categorical).fit(data)
    >>> stage_1 = data[data["stage"] == 1]
    >>> recommendations = model.predict_stage(stage_1, stage=1)
    """

    def __init__(
        self,
        actions: Sequence[str],
        numeric_variables: StageVariables,
        categorical_variables: StageVariables = (),
        stages: int | None = None,
        ridge_alpha: float = RIDGE_ALPHA,
        minimum_action_size: int = MINIMUM_ACTION_SIZE,
        prevent_repeated_actions: bool = True,
        eligibility_rule: EligibilityRule | None = None,
    ) -> None:
        # Stores and checks the model settings.
        if len(actions) < 2:
            raise ValueError("At least two treatments are needed.")

        if len(set(actions)) != len(actions):
            raise ValueError("Treatment names must be unique.")

        if ridge_alpha < 0:
            raise ValueError("ridge_alpha must be zero or positive.")

        self.actions = [str(action) for action in actions]
        self.numeric_variables = numeric_variables
        self.categorical_variables = categorical_variables
        self.stages = stages
        self.ridge_alpha = ridge_alpha
        self.minimum_action_size = check_positive_integer(
            minimum_action_size, "minimum_action_size"
        )
        self.prevent_repeated_actions = prevent_repeated_actions
        self.eligibility_rule = eligibility_rule
        self.fit_result_: QLearningFit | None = None

    def stage_variables(self, stage: int) -> tuple[list[str], list[str]]:
        # Returns the numeric and categorical variables used at one stage.
        numeric = _variables_for_stage(self.numeric_variables, stage)
        categorical = _variables_for_stage(self.categorical_variables, stage)
        return numeric, categorical

    def fit(self, data: pd.DataFrame) -> QLearning:
        # Fits the model and raises an error when the fit is not computationally valid.
        """Fit Q-learning by backward induction.

        Parameters
        ----------
        data:
            Long-format data with one row per participant and stage. Required
            columns are ``patient_id``, ``stage``, ``action``, ``reward`` and
            the state variables.

        Returns
        -------
        QLearning
            The fitted model.

        Raises
        ------
        InsufficientDataError
            When a stage-treatment group has fewer than ``minimum_action_size``
            participants.
        """
        result = self.fit_or_report(data)

        if not result.computationally_valid_fit:
            raise InsufficientDataError(str(result.failure_reason))

        return self

    def fit_or_report(self, data: pd.DataFrame) -> QLearningFit:
        # Fits the model and returns an invalid result instead of raising an error.
        """Fit Q-learning and report small treatment groups instead of raising.

        This is the behaviour used in the thesis experiments, in which an
        invalid fit was recorded as a failed repetition.
        """
        stages = self._check_data(data)
        stage_models: dict[int, dict[str, Pipeline]] = {}
        future_values: pd.DataFrame | None = None
        minimum_count = np.inf

        for stage in range(stages, 0, -1):
            stage_data = data[data["stage"].eq(stage)].copy()
            action_counts = stage_data["action"].value_counts().reindex(self.actions, fill_value=0)
            minimum_count = min(minimum_count, action_counts.min())

            if action_counts.min() < self.minimum_action_size:
                reason = (
                    f"At least one stage-treatment group had fewer than "
                    f"{self.minimum_action_size} participants."
                )
                self.fit_result_ = QLearningFit(False, reason, int(minimum_count))
                return self.fit_result_

            if future_values is None:
                stage_data["pseudo_outcome"] = stage_data["reward"]
            else:
                stage_data = stage_data.merge(
                    future_values,
                    on="patient_id",
                    how="left",
                    validate="one_to_one",
                )
                stage_data["pseudo_outcome"] = stage_data["reward"] + stage_data["future_value"]

                if stage_data["pseudo_outcome"].isna().any():
                    raise DTRDataError(
                        f"Some Stage {stage} participants have no Stage {stage + 1} row."
                    )

            numeric, categorical = self.stage_variables(stage)
            model_template = create_q_model(numeric, categorical, self.ridge_alpha)
            models = {}

            for action in self.actions:
                models[action] = fit_action_model(
                    stage_data,
                    numeric + categorical,
                    action,
                    "pseudo_outcome",
                    model_template,
                )

            stage_models[stage] = models
            stage_predictions = self._predict_with_models(stage_data, models, stage)

            future_values = stage_predictions[["patient_id", "recommended_value"]].rename(
                columns={"recommended_value": "future_value"}
            )

        self.stages = stages
        self.fit_result_ = QLearningFit(True, None, int(minimum_count), stage_models)
        return self.fit_result_

    def predict_stage(self, data: pd.DataFrame, stage: int) -> pd.DataFrame:
        # Predicts treatment values and recommendations for one stage.
        """Predict Q-values and recommendations for rows at one stage.

        Returns a copy of ``data`` with these added columns:

        - ``q_<action>``: predicted value of each treatment.
        - ``eligible_q_<action>``: the same value, or NaN when the treatment is
          not eligible for that row.
        - ``recommended_action`` and ``recommended_value``.
        - ``second_best_action`` and ``second_best_value`` (NaN when only one
          treatment is eligible).
        - ``q_margin``: recommended value minus second-best value.
        """
        stage_models = self.stage_models

        if stage not in stage_models:
            raise ValueError(f"Stage must be between 1 and {len(stage_models)}, not {stage}.")

        numeric, categorical = self.stage_variables(stage)
        check_required_columns(data, numeric + categorical, name=f"Stage {stage} data")
        return self._predict_with_models(data, stage_models[stage], stage)

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        # Predicts the recommendation for every row using its own observed history.
        """Recommend a treatment for every row, using the observed history.

        Each row is predicted with the model of its own ``stage``. This gives
        the recommended treatment under the observed treatment history.
        """
        check_required_columns(data, ["stage"])
        predictions = []

        for stage in sorted(pd.unique(data["stage"])):
            stage_data = data[data["stage"].eq(stage)]
            predictions.append(self.predict_stage(stage_data, int(stage)))

        return pd.concat(predictions).loc[data.index]

    @property
    def stage_models(self) -> dict[int, dict[str, Pipeline]]:
        # Returns the fitted models or explains that the model must be fitted first.
        """Fitted Ridge pipelines, indexed by stage and then by treatment."""
        if self.fit_result_ is None:
            raise RuntimeError("The model has not been fitted. Call fit() first.")

        if not self.fit_result_.computationally_valid_fit:
            raise RuntimeError(
                f"The last fit was not computationally valid: {self.fit_result_.failure_reason}"
            )

        return self.fit_result_.stage_models

    def _check_data(self, data: pd.DataFrame) -> int:
        # Validates the training data and returns the number of stages.
        check_required_columns(data, ["patient_id", "stage", "action", "reward"])

        if data.empty:
            raise DTRDataError("The training data are empty.")

        check_actions(data, self.actions)
        check_finite_column(data, "reward")
        observed_stages = int(pd.to_numeric(data["stage"]).to_numpy(dtype=float).max())

        if self.stages is None:
            stages = observed_stages
        else:
            stages = check_positive_integer(self.stages, "stages")

        check_stage_structure(data, stages)

        for stage in range(1, stages + 1):
            numeric, categorical = self.stage_variables(stage)
            check_required_columns(data, numeric + categorical)

        return stages

    def _eligibility_mask(self, data: pd.DataFrame, stage: int) -> np.ndarray:
        # Returns a row-by-treatment matrix that is True where a treatment may be recommended.
        eligible = np.ones((len(data), len(self.actions)), dtype=bool)

        for action_index, action in enumerate(self.actions):
            if self.prevent_repeated_actions:
                received_column = f"received_{action}"

                if received_column in data.columns:
                    eligible[:, action_index] &= data[received_column].to_numpy() != 1
                elif "previous_action" in data.columns:
                    eligible[:, action_index] &= data["previous_action"].to_numpy() != action

            if self.eligibility_rule is not None:
                rule_result = np.asarray(self.eligibility_rule(data, stage, action), dtype=bool)
                eligible[:, action_index] &= rule_result

        return eligible

    def _predict_with_models(
        self,
        data: pd.DataFrame,
        models: Mapping[str, Pipeline],
        stage: int,
    ) -> pd.DataFrame:
        # Adds predicted values, eligibility and recommendations to one stage table.
        numeric, categorical = self.stage_variables(stage)
        variables = numeric + categorical
        results = data.copy()

        for action, model in models.items():
            results[f"q_{action}"] = model.predict(results[variables])

        eligible = self._eligibility_mask(results, stage)
        q_values = results[[f"q_{action}" for action in self.actions]].to_numpy(dtype=float)
        eligible_values = np.where(eligible, q_values, -np.inf)

        if np.isneginf(eligible_values).all(axis=1).any():
            raise DTRDataError(f"At least one Stage {stage} row has no eligible treatment.")

        for action_index, action in enumerate(self.actions):
            results[f"eligible_q_{action}"] = np.where(
                eligible[:, action_index], q_values[:, action_index], np.nan
            )

        row_index = np.arange(len(results))
        best_index = eligible_values.argmax(axis=1)
        best_value = eligible_values[row_index, best_index]

        remaining_values = eligible_values.copy()
        remaining_values[row_index, best_index] = -np.inf
        second_index = remaining_values.argmax(axis=1)
        second_value = remaining_values[row_index, second_index]
        has_second = np.isfinite(second_value)

        action_array = np.asarray(self.actions, dtype=object)
        results["recommended_action"] = action_array[best_index]
        results["recommended_value"] = best_value
        second_best_actions = action_array[second_index].copy()
        second_best_actions[~has_second] = None
        results["second_best_action"] = second_best_actions
        results["second_best_value"] = np.where(has_second, second_value, np.nan)
        results["q_margin"] = results["recommended_value"] - results["second_best_value"]

        return results


def _variables_for_stage(variables: StageVariables, stage: int) -> list[str]:
    # Returns the variable list that applies to one stage.
    if isinstance(variables, Mapping):
        if stage not in variables:
            raise ValueError(f"No variables were given for Stage {stage}.")

        return [str(variable) for variable in variables[stage]]

    if isinstance(variables, str):
        raise TypeError("Variables must be a list of names, not a single string.")

    return [str(variable) for variable in variables]

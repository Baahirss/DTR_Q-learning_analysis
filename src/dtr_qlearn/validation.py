"""Input checks shared by the package modules."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


class DTRDataError(ValueError):
    """Raised when a dataset does not have the structure that Q-learning needs."""


class InvalidTreatmentError(DTRDataError):
    """Raised when a dataset contains a treatment that was not declared."""


class InsufficientDataError(DTRDataError):
    """Raised when a stage-treatment group is too small to fit a model."""


def check_positive_integer(value: object, name: str, minimum: int = 1) -> int:
    # Checks that a value is a whole number of at least the given minimum.
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}.")

    integer_value = int(value)

    if integer_value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {integer_value}.")

    return integer_value


def check_probability(value: float, name: str) -> float:
    # Checks that a value is a proportion in the interval [0, 1).
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")

    if value < 0 or value >= 1:
        raise ValueError(f"{name} must be at least 0 and below 1, not {value}.")

    return float(value)


def check_required_columns(data: pd.DataFrame, columns: Iterable[str], name: str = "data") -> None:
    # Raises a clear error when required columns are missing.
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, not {type(data).__name__}.")

    missing_columns = sorted(set(columns).difference(data.columns))

    if missing_columns:
        raise DTRDataError(f"{name} is missing the required columns: {missing_columns}.")


def check_actions(data: pd.DataFrame, actions: Sequence[str]) -> None:
    # Checks that every observed treatment is one of the declared treatments.
    unknown_actions = sorted(set(data["action"].dropna().astype(str)).difference(actions))

    if unknown_actions:
        raise InvalidTreatmentError(
            f"The data contains treatments that were not declared: {unknown_actions}. "
            f"Declared treatments: {list(actions)}."
        )

    if data["action"].isna().any():
        raise InvalidTreatmentError("The action column contains missing values.")


def check_finite_column(data: pd.DataFrame, column: str) -> None:
    # Checks that a numeric column has no missing or infinite values.
    values = pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise DTRDataError(f"The column '{column}' must contain finite numbers only.")


def check_stage_structure(data: pd.DataFrame, stages: int) -> None:
    # Checks that each participant has one row for each stage from 1 to the final stage.
    observed_stages = set(pd.unique(data["stage"]))
    expected_stages = set(range(1, stages + 1))

    if observed_stages != expected_stages:
        raise DTRDataError(
            f"Expected stages {sorted(expected_stages)}, but found {sorted(observed_stages)}."
        )

    if data.duplicated(["patient_id", "stage"]).any():
        raise DTRDataError("Each participant may have only one row per stage.")

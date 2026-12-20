"""Uncertainty summaries used in the thesis.

- **Wilson interval** for empirical power, a proportion of simulation
  repetitions.
- **Percentile range** (2.5th to 97.5th percentile) across simulation or
  subsample repetitions. This describes variation between repetitions and is
  not a bootstrap confidence interval.
- **Participant bootstrap of fixed predictions**: participants are resampled
  with replacement and the mean of their already-calculated values is
  recomputed. The model is not refitted. The thesis used 200 resamples and
  percentile intervals.
- **Participant bootstrap sample**: whole participants (all their stages) are
  resampled with replacement and given new unique IDs, so the model can be
  refitted on the resampled data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dtr_qlearn.settings import NORMAL_95_CRITICAL_VALUE, RANDOM_SEED
from dtr_qlearn.validation import check_positive_integer, check_required_columns

# Number of participant-bootstrap resamples used for the real-data value in the thesis.
REAL_DATA_BOOTSTRAP_REPETITIONS = 200


def wilson_interval(
    successes: int,
    attempts: int,
    z_value: float = NORMAL_95_CRITICAL_VALUE,
) -> tuple[float, float]:
    # Returns the Wilson score interval for a proportion, in percent.
    """Return the Wilson score interval for ``successes / attempts`` in percent."""
    attempts = check_positive_integer(attempts, "attempts")

    if successes < 0 or successes > attempts:
        raise ValueError("successes must be between 0 and attempts.")

    proportion = successes / attempts
    denominator = 1 + z_value**2 / attempts
    centre = (proportion + z_value**2 / (2 * attempts)) / denominator
    half_width = (
        z_value
        * np.sqrt(proportion * (1 - proportion) / attempts + z_value**2 / (4 * attempts**2))
        / denominator
    )

    lower = max(0.0, centre - half_width) * 100
    upper = min(1.0, centre + half_width) * 100
    return float(lower), float(upper)


def percentile_range(
    values: Sequence[float] | pd.Series | np.ndarray,
    lower_percentile: float = 2.5,
    upper_percentile: float = 97.5,
) -> tuple[float, float]:
    # Returns the lower and upper percentiles of the finite values.
    series = pd.Series(values, dtype=float).dropna()

    if series.empty:
        return float("nan"), float("nan")

    lower = series.quantile(lower_percentile / 100)
    upper = series.quantile(upper_percentile / 100)
    return float(lower), float(upper)


def bootstrap_mean_interval(
    values: pd.DataFrame,
    columns: Sequence[str],
    repetitions: int = REAL_DATA_BOOTSTRAP_REPETITIONS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    # Bootstraps participant-level values and summarises the uncertainty of their means.
    """Participant bootstrap of fixed participant-level values.

    Each row of ``values`` is one participant. In every repetition, the rows
    are resampled with replacement and the mean of each column is calculated.

    Returns
    -------
    pandas.DataFrame
        One row per column with the point estimate, bootstrap mean, bias,
        standard error and the 2.5th and 97.5th percentile interval.
    """
    repetitions = check_positive_integer(repetitions, "repetitions", minimum=2)
    check_required_columns(values, columns, name="values")

    if values.empty:
        raise ValueError("At least one participant is needed for the bootstrap.")

    generator = np.random.default_rng(random_seed)
    participant_index = np.arange(len(values))
    bootstrap_rows = []

    for repetition in range(1, repetitions + 1):
        sampled_index = generator.choice(
            participant_index, size=len(participant_index), replace=True
        )
        bootstrap_sample = values.iloc[sampled_index]
        row: dict[str, float] = {"repetition": repetition}

        for column in columns:
            row[column] = bootstrap_sample[column].mean()

        bootstrap_rows.append(row)

    bootstrap_results = pd.DataFrame(bootstrap_rows)
    summary_rows = []

    for column in columns:
        point_estimate = values[column].mean()
        bootstrap_values = bootstrap_results[column]

        summary_rows.append(
            {
                "metric": column,
                "point_estimate": point_estimate,
                "bootstrap_mean": bootstrap_values.mean(),
                "bootstrap_bias": bootstrap_values.mean() - point_estimate,
                "bootstrap_standard_error": bootstrap_values.std(),
                "confidence_interval_lower": bootstrap_values.quantile(0.025),
                "confidence_interval_upper": bootstrap_values.quantile(0.975),
            }
        )

    return pd.DataFrame(summary_rows)


def make_participant_bootstrap_sample(
    data: pd.DataFrame,
    sample_size: int,
    generator: np.random.Generator,
) -> pd.DataFrame:
    # Resamples whole participants with replacement and gives every copy a unique ID.
    sample_size = check_positive_integer(sample_size, "sample_size")
    check_required_columns(data, ["patient_id"])
    patient_ids = data["patient_id"].drop_duplicates().to_numpy()
    sampled_ids = generator.choice(patient_ids, size=sample_size, replace=True)
    sampled_tables = []

    for bootstrap_id, patient_id in enumerate(sampled_ids, start=1):
        patient_rows = data[data["patient_id"].eq(patient_id)].copy()
        patient_rows["patient_id"] = f"bootstrap_{bootstrap_id}"
        sampled_tables.append(patient_rows)

    return pd.concat(sampled_tables, ignore_index=True)

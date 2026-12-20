"""Tests for Wilson intervals, percentile ranges and bootstrap summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from reference import original_thesis_code as original

from dtr_qlearn import (
    bootstrap_mean_interval,
    make_participant_bootstrap_sample,
    percentile_range,
    wilson_interval,
)


@pytest.mark.parametrize(
    ("successes", "attempts"), [(0, 100), (25, 100), (91, 100), (100, 100), (3, 7)]
)
def test_wilson_interval_matches_original(successes, attempts):
    # Regression test: the Wilson interval equals the original notebook function.
    assert wilson_interval(successes, attempts) == pytest.approx(
        original.wilson_power_interval(successes, attempts)
    )


def test_wilson_interval_contains_the_proportion():
    # Checks the basic property of the interval.
    lower, upper = wilson_interval(40, 100)

    assert lower < 40 < upper
    assert 0 <= lower
    assert upper <= 100


def test_wilson_interval_rejects_impossible_counts():
    # Checks input validation of the Wilson interval.
    with pytest.raises(ValueError, match="between 0 and attempts"):
        wilson_interval(11, 10)

    with pytest.raises(ValueError, match="at least 1"):
        wilson_interval(1, 0)


def test_percentile_range_ignores_missing_values():
    # Checks the 2.5th and 97.5th percentiles.
    values = pd.Series([*range(1, 101), np.nan])
    lower, upper = percentile_range(values)

    assert lower == pytest.approx(pd.Series(range(1, 101)).quantile(0.025))
    assert upper == pytest.approx(pd.Series(range(1, 101)).quantile(0.975))


def test_percentile_range_of_empty_values_is_undefined():
    # Checks that an empty input returns NaN instead of failing.
    lower, upper = percentile_range([])

    assert np.isnan(lower)
    assert np.isnan(upper)


def test_bootstrap_matches_original_procedure():
    # Regression test: repeats the thesis bootstrap of fixed participant-level values.
    generator = np.random.default_rng(5)
    values = pd.DataFrame(
        {
            "observed": generator.normal(3, 5, 263),
            "predicted": generator.normal(13, 2, 263),
        }
    )
    summary = bootstrap_mean_interval(
        values, ["observed", "predicted"], repetitions=200, random_seed=2026
    )

    bootstrap_generator = np.random.default_rng(2026)
    index = np.arange(len(values))
    means = []

    for _ in range(200):
        sampled = values.iloc[bootstrap_generator.choice(index, size=len(index), replace=True)]
        means.append(sampled["observed"].mean())

    observed_row = summary.set_index("metric").loc["observed"]

    assert observed_row["point_estimate"] == pytest.approx(values["observed"].mean())
    assert observed_row["confidence_interval_lower"] == pytest.approx(
        pd.Series(means).quantile(0.025)
    )
    assert observed_row["confidence_interval_upper"] == pytest.approx(
        pd.Series(means).quantile(0.975)
    )
    assert observed_row["bootstrap_standard_error"] == pytest.approx(pd.Series(means).std())


def test_bootstrap_interval_narrows_with_more_participants():
    # Checks that uncertainty decreases as the sample size increases.
    generator = np.random.default_rng(1)
    small = pd.DataFrame({"value": generator.normal(0, 1, 50)})
    large = pd.DataFrame({"value": generator.normal(0, 1, 2000)})
    small_summary = bootstrap_mean_interval(small, ["value"], repetitions=200).iloc[0]
    large_summary = bootstrap_mean_interval(large, ["value"], repetitions=200).iloc[0]

    assert large_summary["bootstrap_standard_error"] < small_summary["bootstrap_standard_error"]


def test_bootstrap_rejects_empty_values():
    # Checks the bootstrap input validation.
    with pytest.raises(ValueError, match="At least one participant"):
        bootstrap_mean_interval(pd.DataFrame({"value": []}), ["value"])


def test_participant_bootstrap_sample_matches_original():
    # Regression test: whole participants are resampled with new unique IDs.
    data = pd.DataFrame(
        {
            "patient_id": np.repeat([f"p{number}" for number in range(10)], 2),
            "stage": [1, 2] * 10,
            "reward": np.arange(20, dtype=float),
        }
    )
    package_sample = make_participant_bootstrap_sample(data, 10, np.random.default_rng(4))
    original_sample = original.make_participant_bootstrap_sample(data, 10, np.random.default_rng(4))

    assert package_sample.equals(original_sample)
    assert package_sample["patient_id"].nunique() == 10
    assert package_sample.groupby("patient_id").size().eq(2).all()

"""Tests for policy agreement and stability measures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from reference import original_thesis_code as original

from dtr_qlearn import (
    modal_agreement,
    pairwise_agreement,
    reference_agreement,
    stable_mode,
    stage_agreement,
)


@pytest.fixture
def repeated_predictions():
    # Creates repeated synthetic recommendations for two sample sizes.
    generator = np.random.default_rng(10)
    rows = []

    for sample_size, repetitions in [(50, 20), (100, 20), (263, 1)]:
        for repetition in range(1, repetitions + 1):
            for patient in range(30):
                rows.append(
                    {
                        "sample_size": sample_size,
                        "repetition": repetition,
                        "patient_id": patient,
                        "recommended_stage_1_action": generator.choice(["a", "b", "c"]),
                    }
                )

    return pd.DataFrame(rows)


def test_pairwise_agreement_matches_original(repeated_predictions):
    # Regression test: pairwise agreement equals the original notebook function.
    original_result = original.calculate_pairwise_agreement(
        repeated_predictions, "recommended_stage_1_action", "agreement"
    )
    package_result = pairwise_agreement(repeated_predictions, "recommended_stage_1_action")

    assert np.allclose(original_result["agreement"] * 100, package_result["pairwise_agreement"])
    assert package_result.set_index("sample_size").loc[263, "pairwise_agreement"] == 100


def test_stable_mode_breaks_ties_alphabetically():
    # Checks the deterministic tie-breaking used in the thesis.
    assert stable_mode(pd.Series(["b", "a", "b", "a"])) == "a"
    assert stable_mode(pd.Series(["c", "c", "a"])) == "c"
    assert stable_mode(pd.Series(["b", "a", "b", "a"])) == original.stable_mode(
        pd.Series(["b", "a", "b", "a"])
    )


def test_modal_agreement_is_full_for_identical_repetitions():
    # Checks that identical repeated recommendations give 100% modal agreement.
    predictions = pd.DataFrame(
        {
            "sample_size": [50] * 6,
            "repetition": [1, 1, 2, 2, 3, 3],
            "patient_id": [1, 2, 1, 2, 1, 2],
            "recommendation": ["a", "b", "a", "b", "a", "b"],
        }
    )
    result = modal_agreement(predictions, "recommendation")

    assert result["modal_agreement"].iloc[0] == 100


def test_reference_agreement_percentage():
    # Checks agreement between two recommendation series.
    assert (
        reference_agreement(pd.Series(["a", "b", "c", "d"]), pd.Series(["a", "b", "x", "y"])) == 50
    )


def test_reference_agreement_rejects_unequal_lengths():
    # Checks input validation.
    with pytest.raises(ValueError, match="same length"):
        reference_agreement(pd.Series(["a"]), pd.Series(["a", "b"]))

    with pytest.raises(ValueError, match="At least one"):
        reference_agreement(pd.Series([], dtype=object), pd.Series([], dtype=object))


def test_stage_agreement_requires_all_stages_for_overall_agreement():
    # Checks stage-specific and all-stage agreement.
    policy = pd.DataFrame(
        {
            "patient_id": [1, 2, 3, 4],
            "recommended_stage_1_action": ["a", "a", "b", "b"],
            "recommended_stage_2_action": ["c", "d", "c", "d"],
        }
    )
    reference = pd.DataFrame(
        {
            "patient_id": [1, 2, 3, 4],
            "recommended_stage_1_action": ["a", "a", "a", "b"],
            "recommended_stage_2_action": ["c", "c", "c", "d"],
        }
    )
    result = stage_agreement(policy, reference)

    assert result == {
        "stage_1_agreement": 75.0,
        "stage_2_agreement": 75.0,
        "all_stage_agreement": 50.0,
    }

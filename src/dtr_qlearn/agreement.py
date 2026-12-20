"""Policy agreement and stability measures from the real-data analysis.

These measures compare learned regimes with each other. They do not use a known
optimal regime, so they describe stability rather than correctness:

- **Reference-policy agreement**: percentage of participants whose
  recommendation from a smaller-sample policy equals the recommendation from a
  reference policy (in the thesis, the full-sample policy).
- **Pairwise agreement**: the average probability that two policies fitted to
  different subsamples of the same size give the same recommendation to the
  same participant.
- **Modal agreement**: percentage of repeated recommendations that equal the
  most common recommendation for that participant.

In simulations, agreement with the known optimal regime is called stage
accuracy and is calculated in :mod:`dtr_qlearn.evaluation`.
"""

from __future__ import annotations

import pandas as pd

from dtr_qlearn.validation import check_required_columns


def reference_agreement(
    recommended_actions: pd.Series,
    reference_actions: pd.Series,
) -> float:
    # Returns the percentage of rows in which two sets of recommendations are equal.
    if len(recommended_actions) != len(reference_actions):
        raise ValueError("Both recommendation series must have the same length.")

    if len(recommended_actions) == 0:
        raise ValueError("At least one recommendation is needed.")

    matches = recommended_actions.to_numpy() == reference_actions.to_numpy()
    return float(matches.mean() * 100)


def stage_agreement(
    policy: pd.DataFrame,
    reference_policy: pd.DataFrame,
    stages: int = 2,
) -> dict[str, float]:
    # Returns stage-specific and all-stage agreement between a policy and a reference policy.
    """Compare two policies participant by participant.

    Both tables need ``patient_id`` and ``recommended_stage_<k>_action``
    columns. The result contains ``stage_<k>_agreement`` for each stage and
    ``all_stage_agreement``, which requires every stage to match for the
    same participant. All values are percentages.
    """
    action_columns = [f"recommended_stage_{stage}_action" for stage in range(1, stages + 1)]
    check_required_columns(policy, ["patient_id", *action_columns], name="policy")
    check_required_columns(reference_policy, ["patient_id", *action_columns], name="reference")

    merged = policy[["patient_id", *action_columns]].merge(
        reference_policy[["patient_id", *action_columns]],
        on="patient_id",
        how="inner",
        suffixes=("", "_reference"),
        validate="one_to_one",
    )

    if merged.empty:
        raise ValueError("The policy and the reference policy share no participants.")

    results = {}
    all_stages_match = pd.Series(True, index=merged.index)

    for stage, column in enumerate(action_columns, start=1):
        stage_match = merged[column].eq(merged[f"{column}_reference"])
        all_stages_match &= stage_match
        results[f"stage_{stage}_agreement"] = float(stage_match.mean() * 100)

    results["all_stage_agreement"] = float(all_stages_match.mean() * 100)
    return results


def stable_mode(values: pd.Series) -> object:
    # Returns the most common value and breaks ties by sorted order.
    counts = values.value_counts()
    tied_values = counts[counts.eq(counts.max())].index
    return sorted(tied_values)[0]


def pairwise_agreement(
    predictions: pd.DataFrame,
    column: str,
    group_column: str = "sample_size",
) -> pd.DataFrame:
    # Calculates agreement between every pair of repeated policies within each group.
    """Return pairwise agreement in percent for each group (for example sample size).

    ``predictions`` needs one row per group, repetition and participant, with
    the columns ``patient_id``, ``repetition``, ``group_column`` and
    ``column``. For each participant, the share of ordered repetition pairs
    that agree is calculated, and the result is averaged over participants.
    When a group has only one repetition, agreement is defined as 100%.
    """
    check_required_columns(predictions, ["patient_id", "repetition", group_column, column])
    rows = []

    for group, group_data in predictions.groupby(group_column):
        repetitions = group_data["repetition"].nunique()

        if repetitions == 1:
            agreement = 1.0
        else:
            counts = group_data.groupby(["patient_id", column]).size()
            matching_pairs = counts.mul(counts - 1).groupby(level=0).sum()
            agreement = (matching_pairs / (repetitions * (repetitions - 1))).mean()

        rows.append({group_column: group, "pairwise_agreement": float(agreement) * 100})

    return pd.DataFrame(rows)


def modal_agreement(
    predictions: pd.DataFrame,
    column: str,
    group_column: str = "sample_size",
) -> pd.DataFrame:
    # Calculates how often repeated recommendations equal each participant's modal recommendation.
    check_required_columns(predictions, ["patient_id", group_column, column])
    modal_values = predictions.groupby([group_column, "patient_id"])[column].transform(stable_mode)
    matches = predictions[column].eq(modal_values)

    summary = matches.groupby(predictions[group_column]).mean().mul(100)
    return summary.rename("modal_agreement").reset_index()

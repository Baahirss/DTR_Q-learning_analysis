"""Plots of simulation summaries.

Matplotlib is an optional dependency. Install it with
``pip install "dtr-qlearn[plot]"``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@dataclass(frozen=True)
class MetricDescription:
    """Labels and summary columns of one simulation measure."""

    title: str
    axis_label: str
    mean_column: str
    lower_column: str
    upper_column: str
    band_description: str


METRICS = {
    "empirical_power": MetricDescription(
        title="Empirical power",
        axis_label="Empirical power (%)",
        mean_column="empirical_power",
        lower_column="empirical_power_lower",
        upper_column="empirical_power_upper",
        band_description="95% Wilson interval",
    ),
    "exact_sequence_accuracy": MetricDescription(
        title="Exact treatment-sequence accuracy",
        axis_label="Participants with the optimal sequence (%)",
        mean_column="exact_sequence_accuracy_mean",
        lower_column="exact_sequence_accuracy_lower",
        upper_column="exact_sequence_accuracy_upper",
        band_description="2.5th to 97.5th percentile across repetitions",
    ),
    "normalized_value_recovery": MetricDescription(
        title="Normalised policy-value recovery",
        axis_label="Improvement over random policy recovered (%)",
        mean_column="normalized_value_recovery_mean",
        lower_column="normalized_value_recovery_lower",
        upper_column="normalized_value_recovery_upper",
        band_description="2.5th to 97.5th percentile across repetitions",
    ),
    "regret": MetricDescription(
        title="Regret",
        axis_label="Expected value lost per participant (reward units)",
        mean_column="regret_mean",
        lower_column="regret_lower",
        upper_column="regret_upper",
        band_description="2.5th to 97.5th percentile across repetitions",
    ),
}


def stage_accuracy_metric(stage: int) -> MetricDescription:
    # Returns the description of the accuracy measure at one stage.
    return MetricDescription(
        title=f"Stage {stage} accuracy",
        axis_label=f"Optimal Stage {stage} treatment chosen (%)",
        mean_column=f"stage_{stage}_accuracy_mean",
        lower_column=f"stage_{stage}_accuracy_lower",
        upper_column=f"stage_{stage}_accuracy_upper",
        band_description="2.5th to 97.5th percentile across repetitions",
    )


def plot_metric_by_sample_size(
    summary: pd.DataFrame,
    metric: str | MetricDescription,
    group_column: str | None = None,
    group_order: Sequence[object] | None = None,
    axis: Axes | None = None,
    show_band: bool = True,
) -> Axes:
    # Draws one simulation measure against the training sample size.
    """Plot a summary measure against sample size, with an uncertainty band.

    Parameters
    ----------
    summary:
        Output of :func:`dtr_qlearn.summarize_simulation_repetitions`.
    metric:
        A key of :data:`METRICS` or a :class:`MetricDescription`.
    group_column:
        Optional column that separates several lines, for example ``"label"``.
    group_order:
        Optional order of the groups in the legend.
    axis:
        Existing Matplotlib axis. A new figure is created when omitted.
    show_band:
        Whether to draw the uncertainty band.
    """
    import matplotlib.pyplot as plt

    if isinstance(metric, str):
        description = METRICS[metric]
    else:
        description = metric

    if axis is None:
        _, axis = plt.subplots(figsize=(7, 4.5))

    groups: list[tuple[Any, pd.DataFrame]] = []

    if group_column is None:
        groups.append((None, summary))
    else:
        if group_order is None:
            group_order = list(pd.unique(summary[group_column]))

        for group in group_order:
            groups.append((group, summary[summary[group_column] == group]))

    for group, group_data in groups:
        group_data = group_data.sort_values("sample_size")
        label = None

        if group is not None:
            label = str(group).replace("_", " ")

        line = axis.plot(
            group_data["sample_size"],
            group_data[description.mean_column],
            marker="o",
            label=label,
        )

        if show_band:
            axis.fill_between(
                group_data["sample_size"],
                group_data[description.lower_column],
                group_data[description.upper_column],
                alpha=0.15,
                color=line[0].get_color(),
            )

    axis.set_xlabel("Training sample size (participants)")
    axis.set_ylabel(description.axis_label)
    axis.set_title(description.title)
    axis.grid(alpha=0.3)

    if group_column is not None:
        axis.legend()

    return axis

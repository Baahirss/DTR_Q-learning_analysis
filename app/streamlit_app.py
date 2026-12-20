"""Sample-size and statistical power calculator for two- to four-stage Q-learning.

Run from the repository root with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Makes calculator_settings importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calculator_settings import (  # noqa: E402
    EXPLORATORY,
    MAXIMUM_FITS_PER_RUN,
    MAXIMUM_SAMPLE_SIZE,
    NEW_CALCULATION,
    THESIS_SETTING,
    classify_configuration,
    load_thesis_summary,
)

from dtr_qlearn import (  # noqa: E402
    SimulationCondition,
    run_simulation_experiment,
    summarize_simulation_repetitions,
)
from dtr_qlearn.plotting import (  # noqa: E402
    plot_metric_by_sample_size,
    stage_accuracy_metric,
)
from dtr_qlearn.settings import (  # noqa: E402
    RANDOM_SEED,
    SIMULATION_EFFECT_SIZES,
    SIMULATION_NOISE_LEVELS,
    SIMULATION_TEST_SIZE,
)

METRIC_EXPLANATIONS = {
    "empirical_power": (
        "The percentage of simulation repetitions in which the learned regime had a "
        "detectable value advantage over a random policy. In each repetition, a "
        "normal-approximation 95% interval was calculated for the learned-minus-random "
        "outcome difference in an independent noisy sample of the same size as the training "
        "sample. A repetition counted as a detection when the lower limit was above zero. "
        "Failed fits counted as non-detections. The band is a 95% Wilson interval."
    ),
    "stage_accuracy": (
        "The percentage of 2,000 test participants whose learned treatment at that stage "
        "equalled the known optimal treatment. This is agreement with the optimal policy, "
        "stage by stage. Exact sequence accuracy requires every stage to match."
    ),
    "normalized_value_recovery": (
        "The percentage of the available improvement over a random policy that the learned "
        "regime recovered: (learned value - random value) / (optimal value - random value) "
        "x 100. 100% equals the optimal regime, 0% equals the random policy and negative "
        "values are worse than random."
    ),
    "regret": (
        "The expected cumulative reward lost per participant by following the learned regime "
        "instead of the known optimal regime: optimal value - learned value. It is expressed "
        "in the simulated reward units. Lower is better and 0 means no loss."
    ),
}

CATEGORY_COLOURS = {
    "Thesis result": "green",
    THESIS_SETTING: "green",
    NEW_CALCULATION: "blue",
    EXPLORATORY: "orange",
}


def category_badge(category: str) -> None:
    # Shows a coloured label that states where a result comes from.
    colour = CATEGORY_COLOURS[category]
    st.markdown(f":{colour}-badge[{category}]")


def show_metric_figure(
    summary: pd.DataFrame,
    metric: str,
    group_column: str | None,
    group_order: list[str] | None,
    stages: int,
) -> None:
    # Draws one metric, or the stage accuracies, against sample size.
    if metric == "stage_accuracy":
        stage_count = min(stages, 2)
        figure, axes = plt.subplots(1, stage_count + 1, figsize=(12, 4))
        plot_metric_by_sample_size(
            summary, "exact_sequence_accuracy", group_column, group_order, axes[0]
        )

        for stage in range(1, stage_count + 1):
            description = stage_accuracy_metric(stage)
            plot_metric_by_sample_size(summary, description, group_column, group_order, axes[stage])

        for axis in axes:
            axis.set_ylim(0, 100)
    else:
        figure, axis = plt.subplots(figsize=(8, 4.5))
        plot_metric_by_sample_size(summary, metric, group_column, group_order, axis)

        if metric in ["empirical_power", "normalized_value_recovery"]:
            axis.set_ylim(min(0, axis.get_ylim()[0]), 100)

    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)
    st.caption(METRIC_EXPLANATIONS[metric])


def show_metric_tabs(
    summary: pd.DataFrame,
    group_column: str | None,
    group_order: list[str] | None,
    stages: int,
) -> None:
    # Shows one tab per metric.
    tab_names = ["Statistical power", "Policy agreement", "Value recovery", "Regret"]
    metric_names = ["empirical_power", "stage_accuracy", "normalized_value_recovery", "regret"]
    tabs = st.tabs(tab_names)

    for tab, metric in zip(tabs, metric_names, strict=True):
        with tab:
            show_metric_figure(summary, metric, group_column, group_order, stages)


def results_table(summary: pd.DataFrame, group_column: str | None) -> pd.DataFrame:
    # Selects and renames the main summary columns for display.
    columns = {
        "sample_size": "Sample size",
        "computationally_valid_fits": "Valid fits",
        "attempts": "Repetitions",
        "empirical_power": "Power (%)",
        "empirical_power_lower": "Power lower (%)",
        "empirical_power_upper": "Power upper (%)",
        "stage_1_accuracy_mean": "Stage 1 accuracy (%)",
        "stage_2_accuracy_mean": "Stage 2 accuracy (%)",
        "exact_sequence_accuracy_mean": "Exact sequence accuracy (%)",
        "normalized_value_recovery_mean": "Value recovery (%)",
        "regret_mean": "Regret",
        "learned_policy_value_mean": "Learned policy value",
        "optimal_policy_value_mean": "Optimal policy value",
    }

    if group_column is not None:
        columns = {group_column: "Condition", **columns}

    available = [column for column in columns if column in summary.columns]
    table = summary[available].rename(columns=columns)
    return table.round(1)


def show_thesis_results() -> None:
    # Shows the rerun thesis simulation results.
    st.header("Results reproduced from the thesis")
    category_badge("Thesis result")
    st.write(
        "These results come from the three simulation experiments of the thesis. They were "
        "rerun with the `dtr-qlearn` package using the original seeds and 100 repetitions per "
        "setting, and they match the thesis tables. No new simulation is run on this page."
    )

    experiment_labels = {
        "Sample size and treatment signal (primary)": "primary",
        "Number of stages and treatments (structural)": "structure",
        "Noise, missingness and nonlinear rewards (sensitivity)": "sensitivity",
    }
    selected_label = st.selectbox("Thesis experiment", list(experiment_labels))
    experiment_name = experiment_labels[selected_label]

    try:
        summary = load_thesis_summary(experiment_name)
    except FileNotFoundError as error:
        st.error(str(error))
        return

    group_order = list(pd.unique(summary["label"]))
    stages = int(summary["stages"].max())

    if experiment_name == "primary":
        st.write(
            "Two stages and four treatments, with small (0.5), medium (1.0) and large (1.5) "
            "treatment-signal multipliers, medium noise and linear rewards."
        )
    elif experiment_name == "structure":
        st.write(
            "Medium treatment signal with two to four stages and two to four treatments. "
            "In designs where the number of stages equals the number of treatments, every "
            "sequence contains all treatments in a different order, and performance did not "
            "improve with sample size."
        )
    else:
        st.write(
            "Two stages, four treatments and a medium treatment signal, with one factor "
            "changed at a time: noise, baseline missingness or a nonlinear reward function."
        )

    show_metric_tabs(summary, "label", group_order, stages)

    with st.expander("Table of results"):
        st.dataframe(results_table(summary, "label"), hide_index=True)


@st.cache_data(show_spinner=False, max_entries=20)
def cached_experiment(
    stages: int,
    action_count: int,
    effect_size: str | float,
    noise_level: str,
    scenario: str,
    missingness: float,
    sample_sizes: tuple[int, ...],
    repetitions: int,
    random_seed: int,
) -> tuple[pd.DataFrame, str, tuple[str, ...]]:
    # Runs and caches one calculator simulation for a given set of inputs.
    condition = SimulationCondition(
        stages=stages,
        action_count=action_count,
        effect_size=effect_size,
        noise_level=noise_level,
        scenario=scenario,
        missingness=missingness,
    )
    classification = classify_configuration(condition, list(sample_sizes), random_seed)
    results = run_simulation_experiment(
        condition,
        sample_sizes=sample_sizes,
        repetitions=repetitions,
        seed_scheme=classification.seed_scheme,
        test_size=SIMULATION_TEST_SIZE,
    )
    summary = summarize_simulation_repetitions(results)
    return summary, classification.category, classification.reasons


def read_sample_sizes(text: str) -> list[int]:
    # Converts a comma-separated list into sorted, unique sample sizes.
    sample_sizes = set()

    for part in text.split(","):
        part = part.strip()

        if not part:
            continue

        if not part.isdigit():
            raise ValueError(f"'{part}' is not a whole number.")

        sample_size = int(part)

        if sample_size < 10 or sample_size > MAXIMUM_SAMPLE_SIZE:
            raise ValueError(f"Sample sizes must be between 10 and {MAXIMUM_SAMPLE_SIZE}.")

        sample_sizes.add(sample_size)

    if not sample_sizes:
        raise ValueError("Enter at least one sample size.")

    return sorted(sample_sizes)


def show_calculator() -> None:
    # Shows the inputs, assumptions, results, interpretation and limitations of a new run.
    st.header("Run a new calculation")
    st.write(
        "Choose a design and the sample sizes to compare. The calculator runs the thesis "
        "simulation procedure: it generates training data, fits Q-learning, evaluates the "
        "learned regime in 2,000 test participants against the known optimal regime, and "
        "runs the power test. Results are reproducible for a given seed."
    )

    st.subheader("1. Inputs")
    input_left, input_right = st.columns(2)

    with input_left:
        sample_size_text = st.text_input(
            "Sample sizes (comma-separated)",
            value="50, 100, 150, 200, 263, 400, 600",
            help="Number of participants in each training dataset. Values from 50 to 600 "
            "were tested in the thesis.",
        )
        signal_options = [*SIMULATION_EFFECT_SIZES, "custom (exploratory)"]
        signal_choice = st.selectbox(
            "Treatment signal",
            signal_options,
            index=1,
            help="Multiplier of the programmed treatment differences: small 0.5, medium 1.0, "
            "large 1.5. These are not standardised (Cohen) effect sizes.",
        )
        effect_size: str | float = signal_choice

        if signal_choice == "custom (exploratory)":
            effect_size = st.number_input(
                "Custom treatment-signal multiplier", 0.1, 3.0, 1.25, 0.05
            )

        stages = st.selectbox("Treatment stages", [2, 3, 4], index=0)
        action_options = [count for count in [2, 3, 4] if count >= stages]
        action_count = st.selectbox(
            "Possible treatments",
            action_options,
            index=len(action_options) - 1,
            help="A treatment cannot be repeated, so there must be at least as many "
            "treatments as stages.",
        )

    with input_right:
        noise_level = st.selectbox(
            "Outcome noise",
            list(SIMULATION_NOISE_LEVELS),
            index=1,
            help="Standard deviation of the reward noise: low 1.5, medium 2.5, high 4.0.",
        )
        missingness_percent = st.selectbox("Missing baseline values (%)", [0, 10, 20], index=0)
        scenario = st.selectbox("Reward function", ["linear", "nonlinear"], index=0)
        repetitions = st.slider(
            "Simulation repetitions per sample size",
            5,
            100,
            20,
            5,
            help="The thesis used 100. Fewer repetitions run faster but give wider bands.",
        )
        random_seed = st.number_input("Random seed", 0, 10**9, RANDOM_SEED, 1)

    if stages == action_count:
        st.warning(
            "The number of stages equals the number of treatments. Every treatment sequence "
            "then contains all treatments and differs only in order. In the thesis, these "
            "designs reached at most 3% power and did not improve with sample size."
        )

    try:
        sample_sizes = read_sample_sizes(sample_size_text)
    except ValueError as error:
        st.error(str(error))
        return

    total_fits = len(sample_sizes) * repetitions

    if total_fits > MAXIMUM_FITS_PER_RUN:
        st.error(
            f"This run needs {total_fits} model fits. Reduce the repetitions or the number of "
            f"sample sizes to at most {MAXIMUM_FITS_PER_RUN} fits."
        )
        return

    condition = SimulationCondition(
        stages=stages,
        action_count=action_count,
        effect_size=effect_size,
        noise_level=noise_level,
        scenario=scenario,
        missingness=missingness_percent / 100,
    )
    classification = classify_configuration(condition, sample_sizes, int(random_seed))

    st.subheader("2. Simulation assumptions")
    category_badge(classification.category)

    for reason in classification.reasons:
        st.write(f"- {reason}")

    st.markdown(
        "- Five baseline state variables from independent standard normal distributions.\n"
        "- Treatments randomly assigned as sequences without repeated treatments.\n"
        "- Rewards depend on the baseline state and on the response to the previous "
        "treatment, plus normal noise.\n"
        "- Q-learning uses one Ridge regression (alpha 1.0) per stage and treatment.\n"
        "- A fit is valid only when every stage-treatment group has at least 5 participants.\n"
        f"- Test population of {SIMULATION_TEST_SIZE:,} simulated participants."
    )

    estimated_seconds = total_fits * 0.4 * stages / 2
    st.caption(f"{total_fits} model fits, estimated time about {estimated_seconds:.0f} seconds.")

    if not st.button("Run simulation", type="primary"):
        return

    with st.spinner("Running simulations..."):
        summary, category, _ = cached_experiment(
            stages,
            action_count,
            effect_size,
            noise_level,
            scenario,
            missingness_percent / 100,
            tuple(sample_sizes),
            repetitions,
            int(random_seed),
        )

    st.subheader("3. Calculated results")
    category_badge(category)
    largest = summary.iloc[-1]
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        f"Power at n = {int(largest['sample_size'])}",
        f"{largest['empirical_power']:.0f}%",
        help=f"95% Wilson interval: {largest['empirical_power_lower']:.0f}% to "
        f"{largest['empirical_power_upper']:.0f}%",
    )
    metric_columns[1].metric(
        "Exact sequence accuracy", f"{largest['exact_sequence_accuracy_mean']:.1f}%"
    )
    metric_columns[2].metric("Value recovery", f"{largest['normalized_value_recovery_mean']:.1f}%")
    metric_columns[3].metric("Regret", f"{largest['regret_mean']:.2f}")

    show_metric_tabs(summary, None, None, stages)
    st.dataframe(results_table(summary, None), hide_index=True)
    st.download_button(
        "Download summary (CSV)",
        summary.to_csv(index=False),
        file_name="dtr_qlearn_sample_size_summary.csv",
    )

    st.subheader("4. Interpretation")
    reaching_power = summary[summary["empirical_power"].ge(80)]

    if reaching_power.empty:
        st.write(
            "None of the chosen sample sizes reached 80% empirical power in this design. "
            "The learned regime could not reliably be distinguished from a random policy."
        )
    else:
        smallest = int(reaching_power["sample_size"].min())
        st.write(
            f"The smallest chosen sample size that reached at least 80% empirical power was "
            f"{smallest} participants. Power concerns the whole learned regime compared with "
            "a random policy. Exact sequence accuracy was lower than value recovery, which "
            "means that the learned regime often chose a different sequence from the optimal "
            "one while still achieving a similar expected value."
        )


def show_limitations() -> None:
    # Explains what the calculator does and does not support.
    st.header("Limitations")
    st.markdown(
        "- This is a simulation-based planning and exploration tool for the Q-learning setting "
        "studied in the thesis. It is not a validated sample-size calculator for all dynamic "
        "treatment regime studies.\n"
        "- The results describe one programmed data-generating process with five baseline "
        "variables. Real studies may have different effects, noise and covariates.\n"
        "- The treatment-signal multiplier is relative to the programmed treatment differences "
        "and cannot be converted into a standardised effect size.\n"
        "- The optimal regime is optimal along the expected-response path, not for every "
        "possible noisy intermediate response.\n"
        "- Empirical power adds noise to expected cumulative values rather than simulating new "
        "trajectories, as in the thesis.\n"
        "- Up to four stages and four treatments are supported, because the generator was "
        "programmed for four treatments.\n"
        "- The real-data results of the e-cOAch study are not part of this tool, because the "
        "participant-level data are confidential."
    )


def main() -> None:
    # Builds the calculator page.
    st.set_page_config(page_title="dtr-qlearn sample-size calculator", layout="wide")
    st.title("Sample size and Q-learning for dynamic treatment regimes")
    st.write(
        "This calculator shows how the training sample size affects the ability of Q-learning "
        "to recover a known optimal dynamic treatment regime. It uses the synthetic simulation "
        "framework of the bachelor thesis *The Effect of Sample Size on Q-Learning for "
        "Estimating Optimal Dynamic Treatment Regimes* and the `dtr-qlearn` package. No "
        "participant data are used."
    )

    page = st.radio(
        "View",
        ["Thesis results", "New calculation", "Limitations"],
        horizontal=True,
    )

    if page == "Thesis results":
        show_thesis_results()
    elif page == "New calculation":
        show_calculator()
    else:
        show_limitations()


main()

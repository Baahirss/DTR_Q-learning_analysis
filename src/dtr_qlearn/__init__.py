"""dtr-qlearn: Q-learning for multi-stage dynamic treatment regimes.

The package contains the reusable parts of the bachelor thesis "The Effect of
Sample Size on Q-Learning for Estimating Optimal Dynamic Treatment Regimes":
backward-induction Q-learning, the synthetic data generator with a known
optimal regime, policy evaluation, uncertainty summaries and repeated
sample-size experiments.
"""

from dtr_qlearn.agreement import (
    modal_agreement,
    pairwise_agreement,
    reference_agreement,
    stable_mode,
    stage_agreement,
)
from dtr_qlearn.evaluation import (
    ValueSuperiorityTest,
    calculate_normalized_value_recovery,
    calculate_raw_value_recovery,
    calculate_regret,
    calculate_simulation_truth,
    cross_fit_q_learning,
    evaluate_simulation_policy,
    run_value_superiority_test,
    summarize_policy_value,
)
from dtr_qlearn.experiments import (
    PRIMARY_EXPERIMENT,
    SENSITIVITY_EXPERIMENT,
    STRUCTURE_EXPERIMENT,
    THESIS_EXPERIMENTS,
    SeedScheme,
    SimulationCondition,
    TestPopulation,
    ThesisExperiment,
    make_test_population,
    run_simulation_experiment,
    run_simulation_repetition,
    run_thesis_experiment,
    summarize_simulation_repetitions,
)
from dtr_qlearn.q_learning import (
    QLearning,
    QLearningFit,
    add_treatment_history,
    create_q_model,
    fit_action_model,
)
from dtr_qlearn.simulation import (
    get_simulation_actions,
    resolve_effect_size,
    resolve_noise_level,
    simulate_dtr_data,
    simulation_expected_rewards,
    simulation_model_variables,
    simulation_q_learning,
)
from dtr_qlearn.uncertainty import (
    bootstrap_mean_interval,
    make_participant_bootstrap_sample,
    percentile_range,
    wilson_interval,
)
from dtr_qlearn.validation import (
    DTRDataError,
    InsufficientDataError,
    InvalidTreatmentError,
)

__version__ = "0.1.0"

__all__ = [
    "PRIMARY_EXPERIMENT",
    "SENSITIVITY_EXPERIMENT",
    "STRUCTURE_EXPERIMENT",
    "THESIS_EXPERIMENTS",
    "DTRDataError",
    "InsufficientDataError",
    "InvalidTreatmentError",
    "QLearning",
    "QLearningFit",
    "SeedScheme",
    "SimulationCondition",
    "TestPopulation",
    "ThesisExperiment",
    "ValueSuperiorityTest",
    "__version__",
    "add_treatment_history",
    "bootstrap_mean_interval",
    "calculate_normalized_value_recovery",
    "calculate_raw_value_recovery",
    "calculate_regret",
    "calculate_simulation_truth",
    "create_q_model",
    "cross_fit_q_learning",
    "evaluate_simulation_policy",
    "fit_action_model",
    "get_simulation_actions",
    "make_participant_bootstrap_sample",
    "make_test_population",
    "modal_agreement",
    "pairwise_agreement",
    "percentile_range",
    "reference_agreement",
    "resolve_effect_size",
    "resolve_noise_level",
    "run_simulation_experiment",
    "run_simulation_repetition",
    "run_thesis_experiment",
    "run_value_superiority_test",
    "simulate_dtr_data",
    "simulation_expected_rewards",
    "simulation_model_variables",
    "simulation_q_learning",
    "stable_mode",
    "stage_agreement",
    "summarize_policy_value",
    "summarize_simulation_repetitions",
    "wilson_interval",
]

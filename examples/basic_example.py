"""Basic dtr-qlearn workflow on synthetic data.

Run with:
    python examples/basic_example.py
"""

from __future__ import annotations

from dtr_qlearn import (
    calculate_simulation_truth,
    evaluate_simulation_policy,
    simulate_dtr_data,
    simulation_q_learning,
)


def main() -> None:
    # Generates data, fits Q-learning, recommends treatments and evaluates the regime.
    training_data, _ = simulate_dtr_data(
        sample_size=263,
        stages=2,
        action_count=4,
        effect_size="medium",
        random_seed=2026,
    )

    model = simulation_q_learning(action_count=4)
    model.fit(training_data)

    stage_1_data = training_data[training_data["stage"].eq(1)]
    stage_1_recommendations = model.predict_stage(stage_1_data, stage=1)

    print("Stage 1 recommendations for the first five participants:")
    print(stage_1_recommendations[["patient_id", "recommended_action", "q_margin"]].head())

    test_data, test_complete = simulate_dtr_data(
        sample_size=2000,
        stages=2,
        action_count=4,
        effect_size="medium",
        random_seed=2027,
    )
    truth = calculate_simulation_truth(
        test_complete,
        stages=2,
        action_count=4,
        effect_size="medium",
        scenario="linear",
    )

    summary, _ = evaluate_simulation_policy(
        model,
        test_data,
        truth,
        effect_size="medium",
        scenario="linear",
    )

    print("\nEvaluation against the known optimal regime:")

    for name, value in summary.items():
        print(f"{name}: {value:.2f}")


if __name__ == "__main__":
    main()

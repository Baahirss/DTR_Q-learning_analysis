"""Rerun the three thesis simulation experiments with their original seeds.

The results are written to app/thesis_results/. They contain synthetic data
only, so they can be shared publicly. The Streamlit calculator reads these
files to show the thesis results without rerunning every simulation.

Usage:
    python scripts/reproduce_thesis_simulations.py primary
    python scripts/reproduce_thesis_simulations.py structure sensitivity
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from dtr_qlearn import THESIS_EXPERIMENTS, run_thesis_experiment, summarize_simulation_repetitions

OUTPUT_FOLDER = Path(__file__).resolve().parents[1] / "app" / "thesis_results"


def report_progress(label: str, condition_number: int, condition_count: int) -> None:
    # Prints which condition is running.
    print(f"Running {label} ({condition_number} of {condition_count})", flush=True)


def reproduce_experiment(name: str) -> None:
    # Reruns one thesis experiment and saves its repetitions and summary.
    experiment = THESIS_EXPERIMENTS[name]
    start_time = time.time()

    results = run_thesis_experiment(experiment, progress=report_progress)
    summary = summarize_simulation_repetitions(
        results,
        ["label", "stages", "action_count", "possible_treatment_sequences", "sample_size"],
    )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FOLDER / f"{name}_repetitions.csv", index=False)
    summary.to_csv(OUTPUT_FOLDER / f"{name}_summary.csv", index=False)

    minutes = (time.time() - start_time) / 60
    print(f"Finished {name} in {minutes:.1f} minutes.", flush=True)


def main() -> None:
    # Runs the experiments named on the command line, or all three.
    names = sys.argv[1:]

    if not names:
        names = list(THESIS_EXPERIMENTS)

    for name in names:
        if name not in THESIS_EXPERIMENTS:
            raise SystemExit(f"Unknown experiment: {name}. Use {list(THESIS_EXPERIMENTS)}.")

        reproduce_experiment(name)


if __name__ == "__main__":
    main()

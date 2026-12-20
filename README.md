# dtr-qlearn

[![CI](https://github.com/Baahirss/DTR_Q-learning_analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/Baahirss/DTR_Q-learning_analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

`dtr-qlearn` is a Python library and an interactive calculator for studying how sample size affects Q-learning when estimating optimal dynamic treatment regimes. It contains the reusable software of the bachelor thesis *The Effect of Sample Size on Q-Learning for Estimating Optimal Dynamic Treatment Regimes* and runs entirely on synthetic data.

## Contents

- [Overview](#overview)
- [Features](#features)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Sample-size calculator](#sample-size-calculator)
- [Tutorial notebook](#tutorial-notebook)
- [Results from the thesis](#results-from-the-thesis)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [References](#references)
- [Citation](#citation)
- [License](#license)

## Overview

A **dynamic treatment regime (DTR)** is a set of decision rules that recommends a treatment at each stage of care based on the patient's history at that stage. **Q-learning** estimates such a regime from data by fitting one regression model per stage, starting at the final stage and working backwards.

Clinical studies often provide randomised treatment assignments, but they can still be too small to estimate a stable regime. The thesis examined how sample size affects Q-learning in two settings:

1. **Real data** from the e-cOAch cross-over study, in which people with hip and/or knee osteoarthritis were randomly allocated to no intervention, physical activity, sleep or weight management across sequential stages [2]. The participant-level data are confidential and are not part of this repository.
2. **Simulation**, in which the optimal regime is known, so that the learned regime can be compared with the truth.

This repository turns the thesis code into software that other researchers and students can install and use. The package reproduces the original simulation results exactly, and a Streamlit calculator presents them to readers who do not want to run Python.

The original thesis notebook is preserved unchanged in [`research/DTR_SS_analysis.ipynb`](research/DTR_SS_analysis.ipynb).

## Features

- **Q-learning by backward induction** for two to four stages, with one Ridge regression model per stage and treatment, as in the thesis.
- **Eligibility rules**: treatments are not repeated, and custom rules can be added (for example the thesis rule that excluded weight management when BMI was below 17.5).
- **Synthetic data generator** with a known optimal regime, configurable sample size, number of stages and treatments, treatment signal, noise, missingness and reward function, and deterministic seeds.
- **Policy evaluation**: stage accuracy, exact sequence accuracy, regret, normalised value recovery and the empirical-power test.
- **Real-data style evaluation**: model-predicted policy value, five-fold cross-fitting and policy agreement between repeated fits.
- **Uncertainty estimation**: Wilson intervals, percentile ranges across repetitions and the participant bootstrap.
- **Repeated sample-size experiments**, including exact reruns of the three thesis simulation experiments.
- **Interactive calculator** built with Streamlit.
- **Typed public API**, tests that compare the package with the original thesis code, and continuous integration.

## How it works

### Synthetic data generation

The simulator draws five baseline state variables from independent standard normal distributions. Each participant is randomly assigned a treatment sequence without replacement, so no treatment appears twice. At later stages, the state also contains the previous treatment, the previous observed reward and indicators of the treatments already received.

Each treatment has a programmed expected reward that depends on the baseline state and on a bounded response to the previous reward. The **treatment signal** multiplies the programmed differences between treatments: 0.5 (small), 1.0 (medium) or 1.5 (large). These are relative multipliers and not standardised (Cohen) effect sizes. Normal noise with a standard deviation of 1.5 (low), 2.5 (medium) or 4.0 (high) is added to obtain the observed rewards. Q-learning receives only the states, the assigned treatments and the observed rewards.

### Q-learning workflow

1. At the final stage, a Ridge regression model (alpha 1.0) is fitted for each treatment to predict the observed reward. Numeric variables are median-imputed and standardised, and categorical variables are mode-imputed and one-hot encoded.
2. At each earlier stage, the outcome is a pseudo-outcome: the observed reward plus the highest predicted value among the treatments that are eligible at the next stage.
3. The recommended treatment at each stage is the eligible treatment with the highest predicted value (Q-value). The Q-value margin is the difference between the best and second-best eligible treatment.
4. A fit is computationally valid only when every stage-treatment group contains at least five participants. Otherwise, the repetition is recorded as a failed fit.

### Policy evaluation

In simulations, the optimal regime is calculated by following every permitted treatment sequence along the expected-response path. The learned regime is followed in an independent test population of 2,000 simulated participants.

| Measure | Definition |
|---|---|
| Stage accuracy | Percentage of participants whose learned treatment at a stage equals the optimal treatment at that stage (agreement with the optimal policy). |
| Exact sequence accuracy | Percentage of participants whose learned treatment equals the optimal treatment at every stage. |
| Regret | V(d\*) − V(d̂): the expected cumulative reward lost by using the learned regime d̂ instead of the optimal regime d\*. |
| Normalised value recovery | (V(d̂) − V(random)) / (V(d\*) − V(random)) × 100: the percentage of the improvement over a random policy that the learned regime recovers. |
| Empirical power | Percentage of repetitions in which a normal-approximation 95% interval for the learned-minus-random value difference, in an independent noisy sample of the training size, lay entirely above zero. Failed fits count as non-detections. |

These quantities are different and must not be interpreted interchangeably. Empirical power concerns the complete learned regime compared with a random policy. It is not the power to detect one treatment effect.

In real data, the optimal regime is unknown. The thesis therefore reported the **model-predicted policy value**, the mean Stage 1 Q-value of the recommended treatment, and **policy agreement** between regimes fitted to repeated participant subsamples and the regime fitted to the full sample. Agreement with a full-sample policy measures stability, not correctness.

### Uncertainty estimation

| Quantity | Method used in the thesis |
|---|---|
| Empirical power | 95% Wilson interval across 100 repetitions. |
| Simulation accuracy and value recovery | 2.5th and 97.5th percentiles across 100 repetitions. These describe variation between repetitions and are not confidence intervals. The package also reports this range for regret, which the thesis reported as a mean only. |
| Real-data model-predicted value | Participant bootstrap of fixed out-of-fold predictions: participants were resampled with replacement 200 times (seed 2026) and the 2.5th and 97.5th percentiles of the resampled means formed the interval. The model was not refitted. |
| Real-data treatment discrimination | Q-learning was refitted in 200 participant bootstrap samples. |

The bootstrap assumes that participants are independent and that the sample represents the target population. In the thesis, the variation between repeated subsamples decreased as the sample size increased. For example, the standard deviation of the cross-fitted predicted value fell from 4.46 points at 50 participants to 0.58 points at 250 participants.

## Project structure

```text
DTR_Q-learning_analysis/
├── src/dtr_qlearn/
│   ├── q_learning.py        # QLearning model, Ridge pipeline, eligibility rules
│   ├── simulation.py        # Synthetic data generator and expected rewards
│   ├── evaluation.py        # Truth, accuracy, regret, value recovery, power test, cross-fitting
│   ├── agreement.py         # Reference, pairwise and modal policy agreement
│   ├── uncertainty.py       # Wilson interval, percentile range, participant bootstrap
│   ├── experiments.py       # Repeated sample-size experiments and the thesis designs
│   ├── plotting.py          # Optional Matplotlib curves
│   ├── settings.py          # Thesis settings (seed 2026, Ridge alpha 1.0, ...)
│   └── validation.py        # Input checks and error types
├── app/
│   ├── streamlit_app.py     # Sample-size calculator
│   ├── calculator_settings.py
│   └── thesis_results/      # Rerun thesis simulation results (synthetic, aggregated)
├── examples/basic_example.py
├── notebooks/dtr_qlearn_tutorial.ipynb
├── research/DTR_SS_analysis.ipynb   # Original thesis notebook, unchanged
├── scripts/
│   ├── reproduce_thesis_simulations.py
│   └── run_notebook.py
├── tests/                   # Unit, integration, regression and style tests
├── .github/workflows/ci.yml
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

The research logic lives in `src/dtr_qlearn`. The calculator, the tutorial and the examples only call the public package and do not contain their own modelling code.

## Requirements

- Python 3.10 to 3.13.
- NumPy, pandas and scikit-learn. These are installed automatically.
- Matplotlib for plots and Streamlit for the calculator. These are optional.

No external services, accounts or API keys are required.

## Installation

The package is not published on PyPI. Install it from GitHub.

Directly from GitHub:

```bash
pip install "git+https://github.com/Baahirss/DTR_Q-learning_analysis.git"
```

From a local copy:

```bash
git clone https://github.com/Baahirss/DTR_Q-learning_analysis.git
cd DTR_Q-learning_analysis
python -m venv .venv
```

Activate the environment. On macOS and Linux:

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Then install the package:

```bash
pip install .
```

Optional extras:

```bash
pip install ".[plot]"      # Matplotlib plots
pip install ".[app]"       # Streamlit calculator
pip install -e ".[dev]"    # Development: tests, linting and type checks
```

To check the installation:

```bash
python -c "import dtr_qlearn; print(dtr_qlearn.__version__)"
```

The expected output is `0.1.0`.

## Quick start

```python
from dtr_qlearn import (
    calculate_simulation_truth,
    evaluate_simulation_policy,
    simulate_dtr_data,
    simulation_q_learning,
)

# Generate a synthetic two-stage dataset with four treatments.
training_data, _ = simulate_dtr_data(sample_size=263, stages=2, action_count=4, random_seed=2026)

# Fit Q-learning with the thesis settings.
model = simulation_q_learning(action_count=4)
model.fit(training_data)

# Recommend Stage 1 treatments.
stage_1_data = training_data[training_data["stage"].eq(1)]
recommendations = model.predict_stage(stage_1_data, stage=1)
print(recommendations[["patient_id", "recommended_action", "q_margin"]].head())

# Evaluate the learned regime against the known optimal regime.
test_data, test_complete = simulate_dtr_data(sample_size=2000, random_seed=2027)
truth = calculate_simulation_truth(
    test_complete, stages=2, action_count=4, effect_size="medium", scenario="linear"
)
summary, _ = evaluate_simulation_policy(
    model, test_data, truth, effect_size="medium", scenario="linear"
)
print(summary)
```

The same workflow is available as a script:

```bash
python examples/basic_example.py
```

### Using your own data

`QLearning` accepts any long-format dataset with one row per participant and stage and the columns `patient_id`, `stage`, `action` and `reward`. `add_treatment_history` adds the previous treatment, previous reward and received-treatment columns.

```python
from dtr_qlearn import QLearning, add_treatment_history

treatments = ["treatment_a", "treatment_b", "treatment_c"]
data = add_treatment_history(my_data, treatments)

model = QLearning(
    actions=treatments,
    numeric_variables=["age", "baseline_score", "previous_reward"],
    categorical_variables=["sex", "previous_action"],
)
model.fit(data)
recommendations = model.predict(data)
```

Different variables can be used at each stage by passing a dictionary such as `{1: [...], 2: [...]}`. An additional eligibility rule can be passed with `eligibility_rule`.

### Running a sample-size experiment

```python
from dtr_qlearn import (
    SimulationCondition,
    run_simulation_experiment,
    summarize_simulation_repetitions,
)

condition = SimulationCondition(stages=2, action_count=4, effect_size="medium")
results = run_simulation_experiment(condition, sample_sizes=[50, 150, 263, 600], repetitions=20)
summary = summarize_simulation_repetitions(results)
print(summary[["sample_size", "empirical_power", "normalized_value_recovery_mean", "regret_mean"]])
```

## Sample-size calculator

The calculator presents the thesis simulation results and runs new simulations with the same procedure.

```bash
pip install ".[app]"
streamlit run app/streamlit_app.py
```

The page opens in the browser at `http://localhost:8501`. It has three views:

- **Thesis results**: the three thesis simulation experiments, rerun with the original seeds. No simulation is run.
- **New calculation**: the user chooses the sample sizes, treatment signal, number of stages and treatments, noise, missingness, reward function, number of repetitions and seed. The results show empirical power, stage and sequence accuracy, value recovery and regret with uncertainty bands.
- **Limitations**: what the tool can and cannot support.

Every new result is labelled with its relation to the thesis:

| Label | Meaning |
|---|---|
| Thesis result | Reproduced from the thesis with the original seeds. |
| Thesis setting rerun | A thesis design with the thesis seed. With 100 repetitions, the result equals the thesis. |
| New calculation | All settings were tested in the thesis, but not in this combination or with this seed. |
| Exploratory | At least one setting lies outside the values tested in the thesis, such as a custom treatment-signal multiplier or a sample size above 600. |

The calculator does not offer settings that the generator cannot run. For example, the number of stages cannot exceed the number of treatments, and at most four stages and four treatments are supported.

## Tutorial notebook

[`notebooks/dtr_qlearn_tutorial.ipynb`](notebooks/dtr_qlearn_tutorial.ipynb) introduces dynamic treatment regimes and two-stage Q-learning, generates synthetic data, fits the model, recommends treatments, evaluates the learned regime, demonstrates cross-fitting and the participant bootstrap, and explores the effect of sample size. It runs from beginning to end in less than one minute without any study data.

```bash
pip install ".[notebook]"
jupyter notebook notebooks/dtr_qlearn_tutorial.ipynb
```

## Results from the thesis

All numbers in this section were copied from the final thesis. The real-data results come from the e-cOAch analysis and cannot be rerun without the confidential data. The simulation results were rerun with this package using the original seeds and were identical to the thesis to the reported precision. The automated test `tests/test_thesis_results.py` checks this.

### Real data: policy stability across sample sizes

The real-data analysis included 263 participants with complete physical-function rewards at two stages (526 patient-stage rows). Policies were fitted to 100 random participant subsamples of each size and compared with the full-sample policy.

| Sample size | Stage 1 agreement | Stage 2 agreement | Both-stage agreement | Pairwise Stage 1 | Pairwise Stage 2 | Pairwise both stages |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 31.5% | 46.6% | 15.2% | 26.8% | 38.4% | 10.5% |
| 100 | 36.9% | 56.1% | 21.1% | 29.9% | 45.4% | 14.0% |
| 150 | 45.5% | 65.7% | 30.7% | 35.0% | 55.5% | 20.1% |
| 200 | 57.0% | 76.1% | 43.8% | 44.7% | 68.0% | 30.9% |
| 250 | 81.8% | 88.8% | 73.0% | 74.0% | 84.5% | 63.1% |

*Source: thesis Table 6. Agreement is with the full-sample (263-participant) policy, which is a reference and not the true optimal regime. Each subsample of 250 contained 250 of the 263 participants used to fit the reference policy.*

### Real data: model-predicted policy value

| Sample size | Observed cumulative reward | Mean cross-fitted predicted policy value | 2.5th–97.5th percentile range | Valid repetitions |
|---:|---:|---:|---:|---:|
| 50 | 3.26 | 25.92 | 17.05–34.71 | 50/100 |
| 100 | 3.25 | 22.31 | 17.44–28.19 | 100/100 |
| 150 | 3.15 | 18.64 | 15.91–21.68 | 100/100 |
| 200 | 2.88 | 15.71 | 13.36–18.21 | 100/100 |
| 250 | 3.02 | 13.96 | 12.91–15.25 | 100/100 |
| 263 | 3.01 | 13.74 | – | Full sample |

*Source: thesis Table 7. Values are in HOOS/KOOS physical-function points. The percentile ranges describe variation across repeated subsamples and are not bootstrap confidence intervals.*

In the full sample, the observed average cumulative physical-function improvement was 3.01 points (bootstrap interval 1.38 to 4.63). The five-fold cross-fitted policy value was 13.74 points (13.11 to 14.55), and the cross-fitted model-predicted value difference was 10.72 points (8.99 to 12.41) (thesis Table 8). These are predictions from the fitted models, not outcomes observed among participants who followed the learned regime, so they are not causal evidence of improvement. Smaller samples produced higher and less stable predicted values.

### Simulation: sample size and treatment signal

Two stages and four treatments, medium noise and linear rewards, with 100 repetitions per setting:

| Treatment signal | Sample size | Exact sequence accuracy | Normalised value recovery | Empirical power |
|---|---:|---:|---:|---:|
| Small (0.5) | 50 | 12.8% | 17.3% | 5% |
| Small (0.5) | 263 | 19.8% | 48.5% | 25% |
| Small (0.5) | 600 | 27.4% | 65.5% | 74% |
| Medium (1.0) | 50 | 15.2% | 30.4% | 12% |
| Medium (1.0) | 263 | 27.8% | 68.1% | 91% |
| Medium (1.0) | 600 | 37.9% | 82.1% | 100% |
| Large (1.5) | 50 | 21.4% | 45.0% | 39% |
| Large (1.5) | 263 | 37.0% | 79.4% | 100% |
| Large (1.5) | 600 | 45.6% | 86.8% | 100% |

*Source: thesis Table 10 and Section 3.2.1. With a large treatment signal, empirical power reached 100% at 150 participants.*

![Empirical power across sample sizes](docs/figures/primary_empirical_power.png)

*Empirical power across sample sizes and treatment-signal strengths, rerun with this package. Shaded regions show 95% Wilson intervals.*

![Normalised value recovery across sample sizes](docs/figures/primary_value_recovery.png)

*Normalised policy-value recovery across sample sizes and treatment-signal strengths, rerun with this package. Shaded regions show the 2.5th and 97.5th percentiles across repetitions.*

Across all treatment signals, normalised value recovery was higher than exact sequence accuracy. Q-learning often learned a sequence that differed from the optimal sequence while still achieving a similar expected value.

### Simulation: number of stages and treatments

| Design | Sample size | Exact sequence accuracy | Normalised value recovery | Empirical power |
|---|---:|---:|---:|---:|
| 2 stages, 2 treatments | 263 | 55.0% | 13.5% | 2% |
| 2 stages, 3 treatments | 263 | 40.2% | 71.9% | 70% |
| 2 stages, 4 treatments | 263 | 29.3% | 69.9% | 92% |
| 3 stages, 3 treatments | 263 | 12.4% | −8.3% | 2% |
| 3 stages, 4 treatments | 263 | 9.8% | 54.9% | 62% |
| 4 stages, 4 treatments | 263 | 2.9% | −2.4% | 3% |
| 2 stages, 4 treatments | 600 | 38.9% | 82.6% | 100% |
| 3 stages, 4 treatments | 600 | 9.4% | 62.8% | 88% |

*Source: thesis Table 11 (medium treatment signal). Negative value recovery means that the learned regime performed worse than the random-policy reference.*

Performance did not improve with sample size when the number of stages equalled the number of treatments. In these designs, every sequence contained all treatments and differed only in order.

### Simulation: noise, missingness and nonlinear rewards

| Condition (n = 263) | Exact sequence accuracy | Normalised value recovery | Regret | Empirical power |
|---|---:|---:|---:|---:|
| Baseline | 29.4% | 70.9% | 0.46 | 91% |
| Low noise | 35.6% | 81.0% | 0.30 | 100% |
| High noise | 20.8% | 51.9% | 0.77 | 41% |
| 10% missingness | 28.5% | 65.9% | 0.54 | 93% |
| 20% missingness | 26.1% | 59.3% | 0.65 | 85% |
| Nonlinear reward | 30.3% | 71.7% | 0.53 | 97% |

*Source: thesis Table 12. Regret is in simulated reward units. The baseline differs slightly from the primary and structural results because the three experiments used separate simulation repetitions.*

## Testing and reproducibility

```bash
pip install -e ".[dev,app]"
python -m pytest
```

The test suite runs without any study data and includes:

- **Unit tests** for data generation, input validation, model fitting, prediction, evaluation measures, bootstrap calculations, regret and seed reproducibility.
- **Edge-case tests** for small samples, missing values, unknown treatments, invalid sample sizes, wrong input types and non-finite rewards.
- **Integration tests** of the full pipeline from data generation to evaluation.
- **Regression tests** that compare the package with a verbatim copy of the original thesis functions ([`tests/reference/original_thesis_code.py`](tests/reference/original_thesis_code.py)). These cover the simulator, the simulation and real-data Q-learning, the evaluation, cross-fitting, the bootstrap, pairwise agreement and the Wilson interval.
- **Thesis-number tests** that compare the rerun simulation results with the thesis tables.
- **Style tests** that check the project coding conventions.

Linting, formatting and type checks:

```bash
ruff check .
ruff format --check .
mypy
```

To rerun the thesis simulations (about 10 minutes per experiment on a laptop):

```bash
python scripts/reproduce_thesis_simulations.py primary structure sensitivity
```

The thesis used Python 3.13.5, NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1 and seed 2026. The package was also checked with newer versions of these libraries, and the rerun results were unchanged.

GitHub Actions runs linting, type checks, the tests, the tutorial notebook and a package build on Python 3.10 to 3.13 for every pull request.

## Troubleshooting

| Problem | Solution |
|---|---|
| `InsufficientDataError: At least one stage-treatment group had fewer than 5 participants` | The sample is too small for every treatment to be observed at least five times at every stage. Increase the sample size, or use `fit_or_report` to record the failed fit instead of raising an error. |
| `ModuleNotFoundError: No module named 'matplotlib'` | Install the plotting extra with `pip install ".[plot]"`. |
| `streamlit: command not found` | Install the app extra with `pip install ".[app]"` and activate the virtual environment. |
| The calculator says that a run needs too many model fits | Reduce the number of repetitions or sample sizes. The limit keeps one run under a few minutes. |
| `ValueError: The number of stages cannot exceed the number of treatments` | Treatments are never repeated, so each stage needs a different treatment. |

## Limitations

- The simulation represents one programmed data-generating process with five baseline variables. The results describe the studied Q-learning setting and do not form a validated sample-size calculator for all dynamic treatment regime studies.
- The treatment-signal multipliers are relative to the programmed treatment differences and cannot be converted into standardised effect sizes.
- The optimal regime is optimal along the expected-response path and not for every possible noisy intermediate response.
- Empirical power adds noise to the expected cumulative values rather than simulating new trajectories, as in the thesis.
- The generator supports two to four stages and two to four treatments.
- The real-data results depend on the confidential e-cOAch data and cannot be reproduced from this repository. The e-cOAch preprocessing remains in the original research notebook.
- Model-predicted policy values are predictions and not evidence that the learned regime improves outcomes.

## References

1. Hernán, M.A., Robins, J.M.: *Causal Inference: What If*. Chapman & Hall/CRC, Boca Raton (2020), updated version, December 2024.
2. Pisters, M., Groen, F., de Rooij, M.: Data collection to develop data-driven algorithms for predicting the right advice at the right time in patients with hip and knee osteoarthritis: The e-cOAch cross-over study. Study Protocol KICH1.GZ03.21.005, University Medical Centre Utrecht (2025), version 4.
3. Saghafian, S.: Ambiguous dynamic treatment regimes: A reinforcement learning approach. *Management Science* 70(9), 5667–5690 (2024). https://doi.org/10.1287/mnsc.2022.00883
4. Song, Y., Wang, L.: Multiobjective tree-based reinforcement learning for estimating tolerant dynamic treatment regimes. *Biometrics* 80(1), ujad017 (2024). https://doi.org/10.1093/biomtc/ujad017
5. Zeng, Y., Cai, R., Sun, F., Huang, L., Hao, Z.: A survey on causal reinforcement learning. *IEEE Transactions on Neural Networks and Learning Systems* 36(4), 5942–5962 (2025). https://doi.org/10.1109/TNNLS.2024.3403001

## Citation

If you use this software, please cite it using the information in [`CITATION.cff`](CITATION.cff). GitHub also shows a "Cite this repository" button on the repository page.

## License

This project is licensed under the [MIT License](LICENSE).

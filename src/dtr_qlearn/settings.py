"""Default settings taken from the original thesis analysis.

Every value in this module was copied from ``research/DTR_SS_analysis.ipynb``.
Changing a value here changes the behaviour of the package, so the regression
tests compare the package against the original notebook functions.
"""

from __future__ import annotations

# General analysis settings.
RANDOM_SEED = 2026
MINIMUM_ACTION_SIZE = 5
RIDGE_ALPHA = 1.0
CROSS_FIT_FOLDS = 5

# Simulation settings.
SIMULATION_SAMPLE_SIZES = [50, 100, 150, 200, 263, 400, 600]
SIMULATION_REPETITIONS = 100
SIMULATION_TEST_SIZE = 2000

# Treatment-signal multipliers. These scale the programmed treatment differences.
# They are relative multipliers and not standardised (Cohen) effect sizes.
SIMULATION_EFFECT_SIZES = {"small": 0.5, "medium": 1.0, "large": 1.5}

# Standard deviation of the normal noise added to every observed reward.
SIMULATION_NOISE_LEVELS = {"low": 1.5, "medium": 2.5, "high": 4.0}

SIMULATION_MISSINGNESS_LEVELS = [0.0, 0.1, 0.2]
SIMULATION_SCENARIOS = ["linear", "nonlinear"]
SIMULATION_ACTIONS = ["treatment_1", "treatment_2", "treatment_3", "treatment_4"]
SIMULATION_STATE_VARIABLES = ["x1", "x2", "x3", "x4", "x5"]

# Supported simulation structure.
MINIMUM_STAGES = 2
MAXIMUM_STAGES = 4
MINIMUM_ACTIONS = 2
MAXIMUM_ACTIONS = 4

# Critical value of the normal-approximation 95% interval used for empirical power.
NORMAL_95_CRITICAL_VALUE = 1.96

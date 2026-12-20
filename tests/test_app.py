"""Tests for the sample-size calculator settings and a smoke test of the app."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dtr_qlearn import PRIMARY_EXPERIMENT, SENSITIVITY_EXPERIMENT, SimulationCondition

APP_FOLDER = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_FOLDER))

from calculator_settings import (  # noqa: E402
    EXPLORATORY,
    NEW_CALCULATION,
    THESIS_SETTING,
    classify_configuration,
)


def test_thesis_condition_with_thesis_seed_is_a_rerun():
    # Checks that the medium-signal primary design uses the original thesis seeds.
    classification = classify_configuration(SimulationCondition(), [263], 2026)

    assert classification.category == THESIS_SETTING
    assert classification.seed_scheme == PRIMARY_EXPERIMENT.seed_scheme(1)


def test_sensitivity_condition_uses_sensitivity_seeds():
    # Checks that a sensitivity design is matched to its own seed scheme.
    condition = SimulationCondition(noise_level="high")
    classification = classify_configuration(condition, [263], 2026)

    assert classification.category == THESIS_SETTING
    assert classification.seed_scheme == SENSITIVITY_EXPERIMENT.seed_scheme(2)


def test_untested_combination_is_a_new_calculation():
    # Checks that combining two tested factors is labelled as new.
    condition = SimulationCondition(effect_size="large", noise_level="high")
    classification = classify_configuration(condition, [100, 263], 2026)

    assert classification.category == NEW_CALCULATION


def test_different_seed_is_a_new_calculation():
    # Checks that changing the seed is labelled as new.
    classification = classify_configuration(SimulationCondition(), [263], 1)

    assert classification.category == NEW_CALCULATION
    assert classification.seed_scheme.base_seed == 1


@pytest.mark.parametrize(
    ("condition", "sample_sizes"),
    [
        (SimulationCondition(effect_size=1.25), [263]),
        (SimulationCondition(), [1000]),
        (SimulationCondition(), [20]),
    ],
)
def test_untested_values_are_exploratory(condition, sample_sizes):
    # Checks that values outside the thesis grid are labelled as exploratory.
    classification = classify_configuration(condition, sample_sizes, 2026)

    assert classification.category == EXPLORATORY
    assert classification.reasons


def test_app_starts_and_shows_thesis_results():
    # Starts the Streamlit app and checks that the default page renders without errors.
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app = streamlit_testing.AppTest.from_file(str(APP_FOLDER / "streamlit_app.py"))
    app.run(timeout=60)

    assert not app.exception
    assert "Sample size and Q-learning" in app.title[0].value


def test_app_calculator_page_runs_a_small_simulation():
    # Runs a very small calculation through the app interface.
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app = streamlit_testing.AppTest.from_file(str(APP_FOLDER / "streamlit_app.py"))
    app.run(timeout=60)
    app.radio[0].set_value("New calculation").run(timeout=60)
    app.text_input[0].set_value("100, 200").run(timeout=60)
    app.slider[0].set_value(5).run(timeout=60)
    app.button[0].click().run(timeout=180)

    assert not app.exception
    assert any("Calculated results" in header.value for header in app.subheader)

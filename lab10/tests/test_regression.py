"""Regression test: 1,000 fixed Fashion-MNIST test images must stay above threshold."""

from __future__ import annotations

import pytest

from lab10.src.config import (
    LAB08_REFERENCE_ACCURACY,
    REGRESSION_SAMPLE_COUNT,
    REGRESSION_SAMPLE_SEED,
    REGRESSION_THRESHOLD,
)
from lab10.src.data import load_fmnist_split
from lab10.scripts.evaluate_regression import run_regression


@pytest.fixture(scope="module")
def regression_result(model_artifact):
    images, labels = load_fmnist_split(
        train=False,
        indices=list(range(REGRESSION_SAMPLE_COUNT)),
        batch_size=REGRESSION_SAMPLE_COUNT,
    )
    return run_regression(model_artifact, images, labels)


def test_threshold_uses_absolute_accuracy_units():
    assert LAB08_REFERENCE_ACCURACY == pytest.approx(0.9016)
    assert REGRESSION_THRESHOLD == pytest.approx(0.8816)
    assert REGRESSION_SAMPLE_SEED == 42


def test_regression_uses_exactly_one_thousand_test_images(regression_result):
    assert regression_result["n_images"] == 1000
    assert regression_result["test_indices"] == [0, 999]
    assert regression_result["split"].startswith("official Fashion-MNIST test split")


def test_regression_accuracy_meets_threshold(regression_result):
    measured = float(regression_result["accuracy"])
    assert measured >= REGRESSION_THRESHOLD, (
        f"Measured accuracy {measured:.4f} fell below the regression threshold "
        f"{REGRESSION_THRESHOLD:.4f} (Lab 8 baseline {LAB08_REFERENCE_ACCURACY:.4f} - 0.02)."
    )
    assert regression_result["pass"] is True


def test_regression_accuracy_is_realistic(regression_result):
    measured = float(regression_result["accuracy"])
    assert 0.85 <= measured <= 0.95
    assert regression_result["correct"] == round(measured * 1000)

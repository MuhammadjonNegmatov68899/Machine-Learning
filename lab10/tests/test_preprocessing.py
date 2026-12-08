"""Unit tests for the Lab 10 preprocessing contract."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lab10.src.config import INPUT_SHAPE, NORMALIZATION_MEAN, NORMALIZATION_STD
from lab10.src.model import (
    InvalidImageError,
    normalize_raw_image,
    to_model_tensor,
    validate_normalized_image,
)


def test_normalization_shape_and_dtype():
    raw = np.zeros(INPUT_SHAPE, dtype=np.float32)
    normalized = normalize_raw_image(raw)
    assert normalized.shape == (28, 28)
    assert normalized.dtype == np.float32


def test_normalization_formula():
    raw = np.full(INPUT_SHAPE, 0.5, dtype=np.float32)
    normalized = normalize_raw_image(raw)
    expected = (0.5 - NORMALIZATION_MEAN) / NORMALIZATION_STD
    assert np.allclose(normalized, expected, atol=1e-6)


def test_normalization_matches_lab07_reference_image(sample_images):
    images, _ = sample_images
    raw_like = images[0] * NORMALIZATION_STD + NORMALIZATION_MEAN
    reconstructed = normalize_raw_image(raw_like)
    assert np.allclose(reconstructed, images[0], atol=2e-6)


def test_normalized_value_range():
    raw = np.random.default_rng(0).random(INPUT_SHAPE, dtype=np.float32)
    normalized = normalize_raw_image(raw)
    assert normalized.min() >= -1.0
    assert normalized.max() <= 3.0


def test_normalize_rejects_wrong_shape():
    with pytest.raises(InvalidImageError, match="shape"):
        normalize_raw_image(np.zeros((27, 28), dtype=np.float32))


def test_normalize_rejects_out_of_range_raw():
    raw = np.zeros(INPUT_SHAPE, dtype=np.float32)
    raw[0, 0] = 2.0
    with pytest.raises(InvalidImageError, match=r"\[0, 1\]"):
        normalize_raw_image(raw)


def test_normalize_rejects_nan():
    raw = np.zeros(INPUT_SHAPE, dtype=np.float32)
    raw[3, 4] = np.nan
    with pytest.raises(InvalidImageError, match="NaN"):
        normalize_raw_image(raw)


def test_normalize_rejects_infinity():
    raw = np.zeros(INPUT_SHAPE, dtype=np.float32)
    raw[3, 4] = np.inf
    with pytest.raises(InvalidImageError, match="infinity"):
        normalize_raw_image(raw)


def test_validate_rejects_wrong_shape():
    with pytest.raises(InvalidImageError, match="shape"):
        validate_normalized_image(np.zeros((28, 27), dtype=np.float32))


def test_validate_rejects_out_of_serving_range():
    image = np.zeros(INPUT_SHAPE, dtype=np.float32)
    image[0, 0] = 99.0
    with pytest.raises(InvalidImageError, match="must lie"):
        validate_normalized_image(image)


def test_validate_rejects_nan_and_infinity():
    nan_image = np.zeros(INPUT_SHAPE, dtype=np.float32)
    nan_image[1, 1] = np.nan
    with pytest.raises(InvalidImageError, match="NaN"):
        validate_normalized_image(nan_image)

    inf_image = np.zeros(INPUT_SHAPE, dtype=np.float32)
    inf_image[1, 1] = -np.inf
    with pytest.raises(InvalidImageError, match="infinity"):
        validate_normalized_image(inf_image)


def test_preprocessing_is_deterministic(sample_images):
    images, _ = sample_images
    first = to_model_tensor(images[0])
    second = to_model_tensor(images[0].copy())
    assert first.shape == (1, 1, 28, 28)
    assert first.dtype == torch.float32
    assert np.array_equal(first.numpy(), second.numpy())


def test_validate_returns_copy():
    image = np.zeros(INPUT_SHAPE, dtype=np.float32)
    validated = validate_normalized_image(image)
    validated[0, 0] = 1.0
    assert image[0, 0] == 0.0

import numpy as np
import pytest
from src.experiment import corrupt_labels, evaluate


def test_corruption_count_and_original_unchanged():
    labels = np.array([0, 1] * 50)
    original = labels.copy()

    order = np.random.default_rng(42).permutation(len(labels))
    noisy = corrupt_labels(labels, 0.3, order)

    assert np.sum(noisy != labels) == 30
    np.testing.assert_array_equal(labels, original)


def test_zero_noise():
    labels = np.array([0, 1, 1, 0])
    order = np.random.default_rng(0).permutation(len(labels))

    noisy = corrupt_labels(labels, 0, order)

    np.testing.assert_array_equal(noisy, labels)


def test_perfect_predictions():
    result = evaluate(
        np.array([0, 1, 0, 1]),
        np.array([0., 1., 0., 1.])
    )

    assert result['roc_auc'] == 1
    assert result['brier'] == 0


def test_invalid_noise_fraction():
    labels = np.array([0, 1])
    order = np.array([0, 1])

    with pytest.raises(ValueError):
        corrupt_labels(labels, 1.5, order)

def test_higher_noise_contains_lower_noise():
    labels = np.array([0, 1] * 50)
    order = np.random.default_rng(42).permutation(len(labels))

    low_noise = corrupt_labels(labels, 0.1, order)
    high_noise = corrupt_labels(labels, 0.3, order)

    low_flips = set(np.where(low_noise != labels)[0])
    high_flips = set(np.where(high_noise != labels)[0])

    assert low_flips.issubset(high_flips)

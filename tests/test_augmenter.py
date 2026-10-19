"""
Unit tests for landmark data augmentation module.
"""

import numpy as np
import pytest
from src.features.augmenter import LandmarkAugmenter


def test_augmenter_sample_count_and_shape():
    """Validates that augmentation outputs the requested number of variations with shape (126,)."""
    augmenter = LandmarkAugmenter()
    dummy_vec = np.linspace(0.1, 0.8, 126, dtype=np.float32)

    augmented_list = augmenter.augment_vector(dummy_vec, num_samples=5)

    assert len(augmented_list) == 6  # Original + 5 variations
    for vec in augmented_list:
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (126,)


def test_augmenter_empty_vector():
    """Validates that empty hand vectors remain zero after augmentation."""
    augmenter = LandmarkAugmenter()
    empty_vec = np.zeros(126, dtype=np.float32)

    augmented_list = augmenter.augment_vector(empty_vec, num_samples=3)

    for vec in augmented_list:
        assert np.all(vec == 0.0)


def test_augmenter_invalid_shape():
    """Validates that invalid shape raises ValueError."""
    augmenter = LandmarkAugmenter()
    with pytest.raises(ValueError):
        augmenter.augment_vector(np.zeros(50, dtype=np.float32), num_samples=2)

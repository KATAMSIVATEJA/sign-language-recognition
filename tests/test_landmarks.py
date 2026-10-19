"""
Unit tests for landmark extraction and preprocessing modules.
"""

import numpy as np
import pytest
from src.features.landmark_extractor import LandmarkExtractor, LandmarkResult
from src.features.preprocessor import LandmarkPreprocessor


def test_extractor_on_blank_frame():
    """Validates that a blank image yields an empty 126-dimensional vector."""
    extractor = LandmarkExtractor(model_path="models/hand_landmarker.task")
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    result, processed_frame = extractor.extract(blank)

    assert isinstance(result, LandmarkResult)
    assert result.vector.shape == (126,)
    assert not result.has_left_hand
    assert not result.has_right_hand
    assert np.all(result.vector == 0.0)

    # Validate drawing does not fail on empty hands
    annotated = extractor.draw_landmarks(processed_frame, result)
    assert annotated.shape == processed_frame.shape


def test_preprocessor_empty_vector():
    """Validates normalization of an empty landmark vector."""
    empty_vec = np.zeros(126, dtype=np.float32)
    norm_vec = LandmarkPreprocessor.normalize_vector(empty_vec)

    assert norm_vec.shape == (126,)
    assert np.all(norm_vec == 0.0)


def test_preprocessor_translation_and_scale_invariance():
    """Validates that translating and scaling a hand produces identical normalized coordinates."""
    # Synthetic 21-point hand
    base_hand = np.linspace(0.1, 0.9, 63).reshape((21, 3)).astype(np.float32)

    # Shifted hand (translated by offset)
    offset = np.array([0.5, 0.2, 0.1], dtype=np.float32)
    shifted_hand = base_hand + offset

    # Scaled hand (enlarged by 2.5x)
    wrist = shifted_hand[0]
    scaled_hand = wrist + (shifted_hand - wrist) * 2.5

    norm_base = LandmarkPreprocessor.normalize_hand(base_hand)
    norm_shifted = LandmarkPreprocessor.normalize_hand(shifted_hand)
    norm_scaled = LandmarkPreprocessor.normalize_hand(scaled_hand)

    # Wrist should always be at origin (0, 0, 0)
    assert np.allclose(norm_shifted[0], [0.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(norm_scaled[0], [0.0, 0.0, 0.0], atol=1e-5)

    # Normalized coordinates should match despite shift and scale
    assert np.allclose(norm_shifted, norm_scaled, atol=1e-5)


def test_preprocessor_invalid_vector_size():
    """Validates that invalid vector shapes raise ValueError."""
    with pytest.raises(ValueError):
        LandmarkPreprocessor.normalize_vector(np.zeros(60, dtype=np.float32))

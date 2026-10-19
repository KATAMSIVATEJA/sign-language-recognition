"""
Unit tests for SignClassifier and confidence estimation logic.
"""

import numpy as np
import pandas as pd
from src.recognition.classifier import SignClassifier, PredictionResult


def test_classifier_loading():
    """Validates that the classifier and label encoder load successfully."""
    classifier = SignClassifier()
    assert classifier.is_loaded


def test_classifier_empty_hand():
    """Validates that a zero vector is correctly classified as 'No Hand Detected'."""
    classifier = SignClassifier()
    zero_vec = np.zeros(126, dtype=np.float32)

    pred = classifier.predict(zero_vec)

    assert isinstance(pred, PredictionResult)
    assert pred.label == "No Hand Detected"
    assert pred.confidence == 0.0
    assert pred.status == "UNKNOWN"
    assert len(pred.top_candidates) == 0


def test_classifier_prediction_on_real_sample():
    """Validates inference, confidence score bounds, and top candidate suggestions."""
    classifier = SignClassifier()
    df = pd.read_csv("data/raw/dataset.csv")

    feat_cols = [f"feat_{i}" for i in range(126)]
    sample_vec = df.iloc[0][feat_cols].values.astype(np.float32)

    pred = classifier.predict(sample_vec, top_k=3)

    assert isinstance(pred, PredictionResult)
    assert pred.confidence >= 0.0 and pred.confidence <= 1.0
    assert pred.status in ("CONFIDENT", "UNCERTAIN", "UNKNOWN")
    assert len(pred.top_candidates) == 3

    # Candidates should be sorted by confidence descending
    probs = [p for _, p in pred.top_candidates]
    assert probs == sorted(probs, reverse=True)

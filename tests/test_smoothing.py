"""
Unit tests for TemporalSmoother and debounce logic.
"""

import numpy as np
from src.recognition.classifier import PredictionResult
from src.recognition.smoothing import TemporalSmoother


def make_dummy_pred(label: str, conf: float = 0.95) -> PredictionResult:
    return PredictionResult(
        label=label,
        confidence=conf,
        status="CONFIDENT",
        top_candidates=[(label, conf)],
        raw_probabilities=np.array([conf]),
    )


def test_smoother_filters_single_frame_flicker():
    """Validates that a single outlier frame does not derail the dominant sign."""
    smoother = TemporalSmoother(window_size=7, debounce_frames=3)

    # Feed 4 consecutive "Help" predictions
    for _ in range(4):
        res = smoother.update(make_dummy_pred("Help"))
    assert res.label == "Help"

    # Feed 1 flicker frame of "Water"
    res_flicker = smoother.update(make_dummy_pred("Water"))
    # Should still retain "Help" as dominant / stable sign
    assert res_flicker.label == "Help"


def test_smoother_debounces_transition():
    """Validates that changing signs requires sustained consecutive frames."""
    smoother = TemporalSmoother(window_size=5, debounce_frames=3)

    # Establish "Yes" as stable sign
    for _ in range(5):
        smoother.update(make_dummy_pred("Yes"))

    # Feed 1 frame of "No" -> Should not yet switch
    res1 = smoother.update(make_dummy_pred("No"))
    assert res1.label == "Yes"

    # Feed 2nd frame of "No" -> Still not committed
    res2 = smoother.update(make_dummy_pred("No"))
    assert res2.label == "Yes"

    # Feed 3rd frame of "No" -> Debounce reached, should commit to "No"
    res3 = smoother.update(make_dummy_pred("No"))
    assert res3.label == "No"


def test_smoother_reset():
    """Validates that reset clears windows and state."""
    smoother = TemporalSmoother()
    smoother.update(make_dummy_pred("Doctor"))
    assert len(smoother.label_window) > 0

    smoother.reset()
    assert len(smoother.label_window) == 0
    assert smoother._current_stable_sign == "None"

"""
Temporal smoothing and debounce module for SignBridge.
Eliminates frame-by-frame flicker and stabilizes real-time gesture predictions.
"""

from collections import Counter, deque
from typing import Optional
import numpy as np

from src.recognition.classifier import PredictionResult


class TemporalSmoother:
    """Stabilizes real-time predictions across consecutive video frames."""

    def __init__(
        self,
        window_size: int = 7,
        debounce_frames: int = 4,
    ):
        self.window_size = window_size
        self.debounce_frames = debounce_frames

        self.label_window: deque = deque(maxlen=window_size)
        self.confidence_window: deque = deque(maxlen=window_size)

        self._current_stable_sign: str = "None"
        self._consecutive_count: int = 0
        self._last_candidate: str = "None"

    def update(self, pred: PredictionResult) -> PredictionResult:
        """
        Processes a new raw frame prediction and applies sliding window smoothing.

        Args:
            pred: PredictionResult from the current camera frame.

        Returns:
            Smoothed PredictionResult with stable label and averaged confidence.
        """
        # If no hand or model not loaded, reset and pass through
        if pred.status == "UNKNOWN" and pred.label in ("No Hand Detected", "Model Not Loaded"):
            self.reset()
            return pred

        self.label_window.append(pred.label)
        self.confidence_window.append(pred.confidence)

        # Majority voting across the sliding window
        label_counts = Counter(self.label_window)
        dominant_label, dominant_count = label_counts.most_common(1)[0]

        # Calculate average confidence for the dominant sign
        dominant_confidences = [
            c for l, c in zip(self.label_window, self.confidence_window) if l == dominant_label
        ]
        avg_confidence = float(np.mean(dominant_confidences)) if dominant_confidences else pred.confidence

        # Debounce logic: requires consistency of incoming sign before committing
        if pred.label == self._last_candidate:
            self._consecutive_count += 1
        else:
            self._last_candidate = pred.label
            self._consecutive_count = 1

        if self._consecutive_count >= self.debounce_frames:
            self._current_stable_sign = pred.label

        # If window is not yet full or debouncing hasn't reached threshold,
        # return stable sign or dominant sign with appropriate status
        final_status = pred.status
        if avg_confidence < 0.60:
            final_status = "UNKNOWN"
        elif avg_confidence < 0.85:
            final_status = "UNCERTAIN"
        else:
            final_status = "CONFIDENT"

        return PredictionResult(
            label=self._current_stable_sign if self._current_stable_sign != "None" else dominant_label,
            confidence=avg_confidence,
            status=final_status,
            top_candidates=pred.top_candidates,
            raw_probabilities=pred.raw_probabilities,
        )

    def reset(self) -> None:
        """Resets the smoothing buffer."""
        self.label_window.clear()
        self.confidence_window.clear()
        self._current_stable_sign = "None"
        self._consecutive_count = 0
        self._last_candidate = "None"

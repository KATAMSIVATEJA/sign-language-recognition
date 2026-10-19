"""
Unit tests for FeedbackLogger and correction events.
"""

from pathlib import Path
import tempfile
import numpy as np
from src.correction.feedback import FeedbackLogger, CorrectionEvent


def test_feedback_logging_and_loading():
    """Validates logging and retrieving correction events in a temporary file."""
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        logger = FeedbackLogger(tmp_path)
        assert logger.total_corrections == 0

        # Log a simulated correction
        dummy_vector = np.linspace(0.1, 0.9, 126, dtype=np.float32)
        event = logger.log_correction(
            vector_126=dummy_vector,
            predicted_label="Water",
            corrected_label="Food",
            confidence=0.72,
        )

        assert isinstance(event, CorrectionEvent)
        assert event.predicted_label == "Water"
        assert event.corrected_label == "Food"
        assert len(event.vector) == 126

        # Check persistence
        assert logger.total_corrections == 1
        loaded = logger.load_corrections()
        assert len(loaded) == 1
        assert loaded[0].corrected_label == "Food"

        # Clear
        logger.clear()
        assert logger.total_corrections == 0
    finally:
        Path(tmp_path).unlink(missing_ok=True)

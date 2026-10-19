"""
User-guided correction and active feedback module for SignBridge.
Logs misclassifications and user overrides for human-in-the-loop adaptation.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Dict, List, Optional
import numpy as np


@dataclass
class CorrectionEvent:
    """Represents a single user-guided correction event."""
    timestamp: int
    predicted_label: str
    corrected_label: str
    confidence: float
    vector: List[float]


class FeedbackLogger:
    """Manages active user correction logging and feedback data storage."""

    def __init__(self, log_path: str = "data/corrections/corrections.jsonl"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_correction(
        self,
        vector_126: np.ndarray,
        predicted_label: str,
        corrected_label: str,
        confidence: float,
    ) -> CorrectionEvent:
        """
        Logs a user override event to the JSON Lines feedback file.

        Args:
            vector_126: The 126-dimensional normalized landmark vector.
            predicted_label: The sign label predicted by the model.
            corrected_label: The true sign label chosen by the user.
            confidence: The model's original confidence score.

        Returns:
            The recorded CorrectionEvent.
        """
        event = CorrectionEvent(
            timestamp=int(time.time()),
            predicted_label=predicted_label,
            corrected_label=corrected_label.strip(),
            confidence=float(confidence),
            vector=[float(v) for v in vector_126.flatten()],
        )

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event)) + "\n")

        return event

    def load_corrections(self) -> List[CorrectionEvent]:
        """Loads all logged correction events from disk."""
        if not self.log_path.exists():
            return []

        events = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    events.append(CorrectionEvent(**data))
                except (json.JSONDecodeError, TypeError):
                    continue
        return events

    @property
    def total_corrections(self) -> int:
        """Returns the total number of logged correction events."""
        return len(self.load_corrections())

    def clear(self) -> None:
        """Clears the correction log file."""
        if self.log_path.exists():
            self.log_path.unlink()

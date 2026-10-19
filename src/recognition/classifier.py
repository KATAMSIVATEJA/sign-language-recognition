"""
Classification and confidence estimation module for SignBridge.
Takes normalized 126-dimensional landmark vectors and produces confidence-aware predictions.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import joblib
import numpy as np
import yaml


@dataclass
class PredictionResult:
    """Container for recognition prediction and confidence metrics."""
    label: str
    confidence: float
    status: str                        # "CONFIDENT", "UNCERTAIN", or "UNKNOWN"
    top_candidates: List[Tuple[str, float]]  # Top 3 (sign, probability) pairs for user correction
    raw_probabilities: np.ndarray


class SignClassifier:
    """Loads trained ML model and performs confidence-aware ISL gesture recognition."""

    def __init__(
        self,
        model_path: str = "models/sign_classifier.joblib",
        label_encoder_path: str = "models/label_encoder.joblib",
        config_path: str = "config/config.yaml",
    ):
        self.model_path = Path(model_path)
        self.label_encoder_path = Path(label_encoder_path)

        # Default thresholds
        self.confident_threshold = 0.85
        self.uncertain_threshold = 0.60

        self._load_config(config_path)
        self.model = None
        self.label_encoder = None
        self._load_model()

    def _load_config(self, config_path: str) -> None:
        """Loads confidence threshold settings from config."""
        path = Path(config_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                rec_cfg = cfg.get("recognition", {})
                self.confident_threshold = rec_cfg.get("confident_threshold", 0.85)
                self.uncertain_threshold = rec_cfg.get("uncertain_threshold", 0.60)

    def _load_model(self) -> None:
        """Loads serialized model and label encoder from disk."""
        if self.model_path.exists() and self.label_encoder_path.exists():
            self.model = joblib.load(self.model_path)
            self.label_encoder = joblib.load(self.label_encoder_path)

    @property
    def is_loaded(self) -> bool:
        """Checks if the classifier model is loaded and ready."""
        return self.model is not None and self.label_encoder is not None

    def predict(self, vector_126: np.ndarray, top_k: int = 3) -> PredictionResult:
        """
        Predicts ISL sign from a 126-dimensional normalized landmark vector.

        Returns:
            PredictionResult with confidence score and status flag.
        """
        if not self.is_loaded:
            return PredictionResult(
                label="Model Not Loaded",
                confidence=0.0,
                status="UNKNOWN",
                top_candidates=[],
                raw_probabilities=np.array([]),
            )

        # Handle empty / non-detected hands
        if np.all(vector_126 == 0.0):
            return PredictionResult(
                label="No Hand Detected",
                confidence=0.0,
                status="UNKNOWN",
                top_candidates=[],
                raw_probabilities=np.zeros(len(self.label_encoder.classes_)),
            )

        feat_vector = vector_126.reshape(1, -1)
        probabilities = self.model.predict_proba(feat_vector)[0]

        # Sort indices by probability descending
        sorted_indices = np.argsort(probabilities)[::-1]
        top_idx = sorted_indices[0]
        top_confidence = float(probabilities[top_idx])
        top_label = str(self.label_encoder.inverse_transform([top_idx])[0])

        # Extract top-K candidate suggestions for user-guided correction
        top_candidates = []
        for idx in sorted_indices[:top_k]:
            cand_label = str(self.label_encoder.inverse_transform([idx])[0])
            cand_prob = float(probabilities[idx])
            top_candidates.append((cand_label, cand_prob))

        # Assign confidence-aware status
        if top_confidence >= self.confident_threshold:
            status = "CONFIDENT"
            final_label = top_label
        elif top_confidence >= self.uncertain_threshold:
            status = "UNCERTAIN"
            final_label = top_label  # Propose top candidate with uncertain flag
        else:
            status = "UNKNOWN"
            final_label = "Unknown Gesture"

        return PredictionResult(
            label=final_label,
            confidence=top_confidence,
            status=status,
            top_candidates=top_candidates,
            raw_probabilities=probabilities,
        )

"""
Preprocessor module for SignBridge.
Performs wrist-centric translation and scale normalization on hand landmark coordinates.
"""

from typing import Optional
import numpy as np


class LandmarkPreprocessor:
    """Normalizes hand landmark vectors for translation and scale invariance."""

    @staticmethod
    def normalize_hand(points_21x3: Optional[np.ndarray]) -> np.ndarray:
        """
        Normalizes a single hand's 21 3D landmarks:
        1. Translates coordinates so the wrist (index 0) is at (0, 0, 0).
        2. Scales coordinates by the maximum Euclidean distance to the wrist.

        Args:
            points_21x3: Array of shape (21, 3) or None.

        Returns:
            Normalized array of shape (21, 3). If input is None or all zeros, returns zeros.
        """
        if points_21x3 is None:
            return np.zeros((21, 3), dtype=np.float32)

        # If hand is empty / non-detected
        if np.all(points_21x3 == 0):
            return np.zeros((21, 3), dtype=np.float32)

        # Step 1: Wrist-centric translation (Wrist is index 0)
        wrist = points_21x3[0]
        centered = points_21x3 - wrist

        # Step 2: Scale normalization by maximum Euclidean distance
        distances = np.linalg.norm(centered, axis=1)
        max_dist = np.max(distances)

        # Prevent division by zero
        if max_dist > 1e-6:
            scaled = centered / max_dist
        else:
            scaled = centered

        return scaled.astype(np.float32)

    @classmethod
    def normalize_vector(cls, vector_126: np.ndarray) -> np.ndarray:
        """
        Normalizes a complete 126-dimensional vector [Left(63), Right(63)].

        Args:
            vector_126: Array of shape (126,).

        Returns:
            Normalized array of shape (126,).
        """
        if len(vector_126) != 126:
            raise ValueError(f"Expected 126-dimensional vector, got shape {vector_126.shape}")

        left_raw = vector_126[:63].reshape((21, 3))
        right_raw = vector_126[63:].reshape((21, 3))

        left_norm = cls.normalize_hand(left_raw).flatten()
        right_norm = cls.normalize_hand(right_raw).flatten()

        return np.concatenate([left_norm, right_norm]).astype(np.float32)
